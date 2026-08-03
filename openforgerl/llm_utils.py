import copy
import numpy as np
import base64
import copy
import os
from transformers import AutoProcessor
from PIL import Image
from io import BytesIO


# OPFORGE_LLM_UTIL_HELPER_PROCESSOR = os.getenv("OPFORGE_LLM_UTIL_HELPER_PROCESSOR", "/data/users/shared/models/Qwen3-VL-8B-Instruct")
OPFORGE_LLM_UTIL_HELPER_PROCESSOR = os.getenv("OPFORGE_LLM_UTIL_HELPER_PROCESSOR", "Qwen/Qwen3-VL-8B-Instruct")
_HELPER_PROCESSOR = AutoProcessor.from_pretrained(OPFORGE_LLM_UTIL_HELPER_PROCESSOR, trust_remote_code=True)


def pil_image_to_base64_str(image: Image.Image) -> str:
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    img_bytes = buffered.getvalue()
    img_b64 = base64.b64encode(img_bytes).decode('utf-8')
    return img_b64


def base64_str_to_pil_image(b64_str: str) -> Image.Image:
    if "data:image/png;base64," in b64_str:
        b64_str = b64_str.split("data:image/png;base64,")[1]
    elif "data:image/jpeg;base64," in b64_str:
        b64_str = b64_str.split("data:image/jpeg;base64,")[1]
    elif "data:image/jpg;base64," in b64_str:
        b64_str = b64_str.split("data:image/jpg;base64,")[1]
    else:
        raise ValueError("Unsupported image format in base64 string.")
    img_bytes = base64.b64decode(b64_str)
    image = Image.open(BytesIO(img_bytes)).convert("RGB")
    return image


def _convert_list_content_to_text(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") in {"text", "input_text", "output_text"}
        ).strip()
    raise ValueError(f"Unsupported content format: {content}")


def _extract_images_and_convert_messages(engine_input, content_format="list"):
    """
    Convert OpenAI API format messages to HuggingFace processor format.
    Extracts PIL images from base64-encoded image_url entries.

    Returns:
        hf_messages: Messages in HF format (with {"type": "image"} markers)
        images: List of PIL Images extracted from the messages
    """
    openai_messages = engine_input['messages']

    hf_messages = []
    tools = engine_input.get('tools', [])
    images = []

    for msg in openai_messages:
        role = msg["role"]
        content = msg.get("content", "")
        tool_calls = msg.get("tool_calls", [])
        reasoning_content = msg.get("reasoning_content", None)

        if content_format == "string":
            if content is None:
                assert tool_calls, f"none content AND no tool_calls? {msg=}"
                content = ""
            elif not isinstance(content, str):
                if isinstance(content, list) and len(content) == 1 and content[0].get("type") == "text":
                    content = content[0]["text"]
                else:
                    raise ValueError(f"Expected content to be a string with {content_format=} got {content=}. full msg={msg}")
            turn = {"role": role, "content": content}
        elif content_format == "list":
            if isinstance(content, str):
                turn = {
                    "role": role,
                    "content": [{"type": "text", "text": content}]
                }
            elif isinstance(content, list):
                hf_content = []
                for item in content:
                    if item["type"] == "text":
                        hf_content.append({"type": "text", "text": item["text"]})
                    elif item["type"] == "image_url":
                        url = item["image_url"]["url"]
                        img = base64_str_to_pil_image(url)
                        hf_content.append({"type": "image", "image": img})
                        images.append(img)
                turn = {"role": role, "content": hf_content}
        else:
            raise ValueError(f"Unsupported content_format: {content_format}")
        
        if tool_calls:
            turn["tool_calls"] = tool_calls
        if reasoning_content:
            turn["reasoning_content"] = reasoning_content
        hf_messages.append(turn)
    return hf_messages, tools, images


def _count_msg_tokens(
    engine_input: dict
):
    hf_messages, tools, images = _extract_images_and_convert_messages(engine_input) 
    raw_prompt = _HELPER_PROCESSOR.tokenizer.apply_chat_template(
        hf_messages,
        images=images,
        tools=tools,
        tokenize=False
    )
    model_inputs = _HELPER_PROCESSOR(
        text=[raw_prompt],
        images=images or None,
        return_tensors="pt",
        do_sample_frames=False,
    )
    return model_inputs['input_ids'].shape[1]


def _find_next_user_assistant_turn_idx(messages):
    if len(messages) < 2:
        return None, None

    start_idx = None
    for idx, msg in enumerate(messages):
        if msg['role'] != 'assistant':
            start_idx = idx
            break
    if start_idx is None:
        print(f"[WARNING] {len(messages)} but no non-assistant found. {messages=}")
        return None, None

    end_idx = None # can be none if messages has NO assistant yet
    for idx, msg in enumerate(messages):
        if idx <= start_idx:
            continue
        if msg['role'] == 'assistant':
            end_idx = idx + 1 # inclusive
            break
    return start_idx, end_idx


def _fix_first_turn_being_tool_call(messages):
    # if a tool_call exist BEFORE any assistant turn appears
    # convert that tool_call to user as otherwise it will throw error
    first_assistant_idx = None
    for idx, turn in enumerate(messages):
        if turn['role'] == 'assistant':
            first_assistant_idx = idx
            break
    
    for idx, turn in enumerate(messages):
        if first_assistant_idx is not None and idx >= first_assistant_idx:
            break
        if turn['role'] == 'tool':
            print(f"[DEBUG] Found tool call before first assistant turn. Converting it to user turn. {turn=}")
            turn['role'] = 'user'
            turn.pop('tool_call_id', None) # remove tool_calls field as it's not a tool turn anymore
    return



def _fix_tool_call_id_mismatch(messages):
    """After trimming, tool messages may be orphaned or misaligned with the
    (now-)preceding assistant turn's tool_calls. This function:
    1. Removes tool messages that have no preceding assistant with tool_calls.
    2. If there are more tool messages than tool_calls, merges excess tool
       messages' content into the last kept tool message.
    3. If there are fewer tool messages than tool_calls, trims the assistant's
       tool_calls list to match.
    4. Reassigns tool_call_ids to match the preceding assistant's tool_calls
       (in order).
    """
    cleaned = []
    # Ordered list of tool_call ids from the most recent assistant turn
    valid_tc_ids = []
    # Count of tool messages consumed so far for the current assistant
    tool_msg_count = 0
    # Reference to the current assistant turn (for trimming its tool_calls)
    current_assistant = None

    def _finalize_assistant_tool_group():
        """If the assistant declared more tool_calls than tool messages we saw,
        pad with dummy tool messages so every tool_call has a response.
        Never modify the assistant's tool_calls."""
        nonlocal current_assistant, tool_msg_count, valid_tc_ids
        if current_assistant is not None and tool_msg_count < len(valid_tc_ids):
            for i in range(tool_msg_count, len(valid_tc_ids)):
                dummy = {
                    "role": "tool",
                    "tool_call_id": valid_tc_ids[i],
                    "content": "[No result available]",
                    "__turninfo__": "dummy-tool",
                }
                cleaned.append(dummy)
                print(
                    f"[DEBUG] Padding dummy tool message for tool_call_id={valid_tc_ids[i]} "
                    f"({i+1}/{len(valid_tc_ids)})"
                )

    for turn in messages:
        if turn['role'] == 'assistant':
            # Finalize previous assistant group if any
            _finalize_assistant_tool_group()
            tool_calls = turn.get('tool_calls', [])
            valid_tc_ids = [tc['id'] for tc in tool_calls] if tool_calls else []
            tool_msg_count = 0
            current_assistant = turn if valid_tc_ids else None
            cleaned.append(turn)
        elif turn['role'] == 'tool':
            if not valid_tc_ids:
                # No preceding assistant with tool_calls — orphaned
                print(f"[DEBUG] Removing orphaned tool message (no preceding assistant tool_calls): tool_call_id={turn.get('tool_call_id')}")
                continue
            if tool_msg_count < len(valid_tc_ids):
                # Assign this tool message to the nth expected tool_call, regardless of
                # its original ID. After trimming the preceding assistant's real results
                # may be gone; the next available tool message (even with a foreign ID)
                # is reassigned to maintain assistant→tool consistency.
                # assistant→tool inconsistency (content mismatch) is preferable to
                # tool→assistant inconsistency (next asst not conditioned on the right input).
                expected_id = valid_tc_ids[tool_msg_count]
                if turn.get('tool_call_id') != expected_id:
                    print(f"[DEBUG] Fixing tool_call_id: {turn.get('tool_call_id')} -> {expected_id}")
                    turn['tool_call_id'] = expected_id
                tool_msg_count += 1
                cleaned.append(turn)
            else:
                # Excess tool message — merge content into the last kept tool message
                last_tool = cleaned[-1]  # guaranteed to be a tool message
                extra_content = turn.get('content', '')
                existing_content = last_tool.get('content', '')
                # Merge content preserving list format when present
                if isinstance(existing_content, list) or isinstance(extra_content, list):
                    # Normalize both to lists of content parts
                    if isinstance(existing_content, list):
                        parts = list(existing_content)
                    else:
                        parts = [{"type": "text", "text": existing_content}] if existing_content else []
                    if isinstance(extra_content, list):
                        parts.extend(extra_content)
                    elif extra_content:
                        parts.append({"type": "text", "text": extra_content})
                    last_tool['content'] = parts
                else:
                    last_tool['content'] = existing_content + "\n" + extra_content
                print(f"[DEBUG] Merging excess tool message into last tool (tool_call_id={last_tool.get('tool_call_id')}): merged tool_call_id={turn.get('tool_call_id')}")
        else:
            _finalize_assistant_tool_group()
            valid_tc_ids = []
            tool_msg_count = 0
            current_assistant = None
            cleaned.append(turn)

    # Finalize the last group if the message list ends with assistant+tools
    _finalize_assistant_tool_group()

    messages.clear()
    messages.extend(cleaned)
    return


def trim_messages(
    engine_input: dict,
    max_tokens: int = -1,
    include_system: bool = True,
    include_first_turn: bool = True,
    buffer_ratio: float = 0.95
):
    """
    assumes engine_input is in OpenAI API format (e.g., multimodal data encoded as base64 str)
    output engine_input['messages'] that are truncated to max_tokens using turn-based truncation
    
    key design principles:
    - alwasy remove complete turns instead of chopping of content within a turn
    - any remainining assistant message is correctly conditioned on the same immediate previous user/tool response
    """
    engine_input_copy = copy.deepcopy(engine_input)
    messages_copy = engine_input_copy['messages']
    tools = engine_input_copy.get('tools', None)
    
    if max_tokens is None or max_tokens <= 0:
        return messages_copy
    safe_max_tokens = int(buffer_ratio * max_tokens)
    curr_tokens = _count_msg_tokens({"messages": messages_copy, "tools": tools})
    start_tokens = curr_tokens
    if curr_tokens <= safe_max_tokens:
        return messages_copy

    if not include_system:
        if messages_copy[0]['role'] == 'system':
            messages_copy.pop(0)
            curr_tokens = _count_msg_tokens({"messages": messages_copy, "tools": tools})
            if curr_tokens <= safe_max_tokens:
                return messages_copy
    _, first_turn_offset = _find_next_user_assistant_turn_idx(messages_copy)
    # there is no data to pop
    if first_turn_offset is None:
        return messages_copy
    
    ## debugging purposes
    start_turn_info = []
    for i, msg in enumerate(messages_copy):
        _info = f"turn{i}-{msg['role']}"
        if msg['role'] == 'assistant' and 'tool_calls' in msg:
            _info += f"-{len(msg['tool_calls'])}toolcalls"
        msg['__turninfo__'] = _info 
        start_turn_info.append(msg['__turninfo__'])
    ## start popping messages
    # When include_first_turn=False, we can remove from the start — but if
    # include_system=True we must still skip the system message at index 0.
    non_first_turn_offset = (
        first_turn_offset if include_first_turn
        else (1 if (include_system and messages_copy and messages_copy[0]['role'] == 'system') else 0)
    )
    end_idx = first_turn_offset
    while curr_tokens > safe_max_tokens:
        # pop the first user-assistant turn
        start_idx, end_idx = _find_next_user_assistant_turn_idx(messages_copy[non_first_turn_offset:])
        if start_idx is None or end_idx is None:
            break
        popped_msgs = []
        for _ in range(end_idx - start_idx):
            pmsg = messages_copy.pop(start_idx + non_first_turn_offset)
            popped_msgs.append(pmsg)
        popped_tokens = _count_msg_tokens({"messages": popped_msgs, "tools": []})
        curr_tokens -= popped_tokens

    _fix_first_turn_being_tool_call(messages_copy)
    _fix_tool_call_id_mismatch(messages_copy)
    # dummies added by the fix function carry __turninfo__='dummy-tool'
    end_turn_info = [msg.pop('__turninfo__', 'dummy-tool') for msg in messages_copy]
    print((
        f"[DEBUG] Truncated to {curr_tokens}. Started with {start_tokens}, safe max tokens {safe_max_tokens}. "
        f"Started seq={start_turn_info}; End seq={end_turn_info}"
    ))
    return messages_copy