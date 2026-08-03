#!/bin/bash
# OSWorld FastAPI Server Entrypoint
# Starts Xvfb, GNOME desktop (same as OSWorld VMs), and the FastAPI server

set -e

# Launch the aks-modal sandbox-agent sidecar if it was injected by the init container.
# Its /health endpoint is served on the orchestrator-owned agent port and is independent
# of the OSWorld FastAPI server below.
if [ -x /opt/sandbox-agent/start.sh ]; then
    /opt/sandbox-agent/start.sh &
fi

# Configuration
DISPLAY_NUM="${DISPLAY_NUM:-99}"
SCREEN_WIDTH="${SCREEN_WIDTH:-1920}"
SCREEN_HEIGHT="${SCREEN_HEIGHT:-1080}"
SCREEN_DEPTH="${SCREEN_DEPTH:-24}"

export DISPLAY=":${DISPLAY_NUM}"
export HOME="/home/user"
export USER="user"
export XDG_RUNTIME_DIR="/tmp/runtime-user"
export XDG_SESSION_TYPE="x11"
export XDG_SESSION_CLASS="user"
export XDG_CURRENT_DESKTOP="GNOME"
export GNOME_SHELL_SESSION_MODE="ubuntu"
export SAL_USE_VCLPLUGIN="gtk3"

# Create runtime directories
mkdir -p "$XDG_RUNTIME_DIR"
chmod 700 "$XDG_RUNTIME_DIR"

prepare_theme_dirs() {
    mkdir -p "$HOME/.config/tint2" "$HOME/.config/pcmanfm/default"
}

write_pcmanfm_config() {
    local wallpaper_path="$1"
    cat > "$HOME/.config/pcmanfm/default/pcmanfm.conf" <<EOF
[config]
bm_open_method=0

[desktop]
wallpaper_common=1
wallpaper=$wallpaper_path
wallpaper_mode=fit
desktop_bg=#BFD7F5
desktop_fg=#243042
desktop_shadow=#FFFFFF
desktop_font=Noto Sans 11
show_wm_menu=0
sort=name;ascending;
show_documents=0
show_trash=1
show_mounts=0
EOF
}

write_tint2_config() {
    cat > "$HOME/.config/tint2/tint2rc" <<'EOF'
# Background 1: panel
rounded = 14
border_width = 0
background_color = #F4F7FB 96
border_color = #DDE5F0 100

# Background 2: active task
rounded = 12
border_width = 0
background_color = #DCE8F7 100
border_color = #B8CCE8 100

# Background 3: inactive task
rounded = 12
border_width = 0
background_color = #FFFFFF 68
border_color = #FFFFFF 0

panel_items = TSC
panel_size = 98% 40
panel_margin = 0 8
panel_padding = 12 6 12
panel_background_id = 1
wm_menu = 1
panel_dock = 0
panel_position = bottom center horizontal
panel_layer = top
panel_monitor = all
panel_shrink = 0
autohide = 0
strut_policy = follow_size
panel_window_name = tint2
disable_transparency = 1
mouse_effects = 0
font_shadow = 0

taskbar_mode = multi_desktop
taskbar_hide_if_empty = 0
taskbar_padding = 0 0 8
taskbar_background_id = 0

task_icon = 1
task_text = 1
task_centered = 1
task_padding = 10 4 10
task_font = Noto Sans 10
task_font_color = #243042 90
task_background_id = 3
task_active_background_id = 2
task_active_font_color = #1B2433 100
task_maximum_size = 180 34
task_tooltip = 1
task_thumbnail = 0

systray_padding = 8 4 8
systray_background_id = 0
systray_sort = ascending
systray_icon_size = 18

time1_format = %H:%M
time1_font = Noto Sans Bold 10
clock_font_color = #243042 100
clock_padding = 10 0
clock_background_id = 0
EOF
}

echo "============================================"
echo "OSWorld FastAPI Server (GNOME Desktop)"
echo "============================================"
echo "Display: $DISPLAY"
echo "Screen: ${SCREEN_WIDTH}x${SCREEN_HEIGHT}x${SCREEN_DEPTH}"
echo "Desktop: GNOME (matching OSWorld VMs)"
echo ""

# Kill any existing processes
pkill -f "Xvfb :${DISPLAY_NUM}" 2>/dev/null || true
pkill -f gnome 2>/dev/null || true
pkill -f mutter 2>/dev/null || true

# Clean up stale lock files
rm -f /tmp/.X${DISPLAY_NUM}-lock 2>/dev/null || true
rm -f /tmp/.X11-unix/X${DISPLAY_NUM} 2>/dev/null || true

# Start Xvfb (virtual X server) with GLX support
echo "Starting Xvfb virtual display..."
Xvfb ":${DISPLAY_NUM}" -screen 0 "${SCREEN_WIDTH}x${SCREEN_HEIGHT}x${SCREEN_DEPTH}" +extension GLX +render -noreset &
XVFB_PID=$!

# Wait for Xvfb to start
sleep 2

# Check if Xvfb is running
if ! kill -0 $XVFB_PID 2>/dev/null; then
    echo "ERROR: Xvfb failed to start"
    exit 1
fi
echo "Xvfb started successfully (PID: $XVFB_PID)"

# Start D-Bus session daemon
echo "Starting D-Bus session..."
export DBUS_SESSION_BUS_ADDRESS=$(dbus-daemon --session --fork --print-address)
echo "D-Bus address: $DBUS_SESSION_BUS_ADDRESS"

# Start gnome-keyring-daemon with an empty-password keyring so apps using
# libsecret (Chrome, LibreOffice web passwords, Nautilus SSH/SMB mounts) don't
# pop a "Choose password for new keyring" dialog on first launch. Piping an
# empty password via stdin unlocks a freshly-created default keyring.
if command -v gnome-keyring-daemon &> /dev/null; then
    echo "Starting gnome-keyring-daemon..."
    eval "$(printf '\n' | gnome-keyring-daemon --daemonize --unlock --components=secrets,pkcs11,ssh)"
    export GNOME_KEYRING_CONTROL SSH_AUTH_SOCK
fi

# Start gvfsd so trash://, recent://, and other GIO URIs resolve. Without
# this, Nautilus's Trash view and `gio trash --list` return "Operation not
# supported", which breaks OSWorld tasks that require restoring a file from
# Trash via the file manager. D-Bus activation isn't firing reliably in this
# stripped container, so we launch it explicitly.
if [ -x /usr/libexec/gvfsd ]; then
    echo "Starting gvfsd..."
    /usr/libexec/gvfsd &
    # gvfsd-fuse mounts gvfs at ~/.gvfs so apps can access remote URIs via
    # normal filesystem paths; harmless if /dev/fuse isn't available.
    if [ -x /usr/libexec/gvfsd-fuse ] && [ -e /dev/fuse ]; then
        mkdir -p "$HOME/.gvfs" 2>/dev/null || true
        /usr/libexec/gvfsd-fuse "$HOME/.gvfs" -f &
    fi
fi

# Start AT-SPI registry (accessibility - required for a11y tree)
echo "Starting AT-SPI registry..."
if [ -f /usr/libexec/at-spi2-registryd ]; then
    /usr/libexec/at-spi2-registryd &
elif [ -f /usr/lib/at-spi2-core/at-spi2-registryd ]; then
    /usr/lib/at-spi2-core/at-spi2-registryd &
fi
sleep 1

# Start GNOME-compatible window manager
# We use mutter (GNOME's window manager) for visual compatibility
echo "Starting window manager..."
DESKTOP_PID=""

# Try mutter first (X11 mode only, not Wayland)
if command -v mutter &> /dev/null; then
    echo "Attempting to start Mutter..."
    mutter --replace --sm-disable 2>/dev/null &
    DESKTOP_PID=$!
    sleep 2
    
    if kill -0 $DESKTOP_PID 2>/dev/null; then
        echo "Mutter started successfully (PID: $DESKTOP_PID)"
    else
        echo "Mutter failed, trying metacity..."
        DESKTOP_PID=""
    fi
fi

# Fallback to metacity if mutter fails
if [ -z "$DESKTOP_PID" ] || ! kill -0 $DESKTOP_PID 2>/dev/null; then
    if command -v metacity &> /dev/null; then
        echo "Starting Metacity window manager..."
        metacity --replace --sm-disable &
        DESKTOP_PID=$!
        sleep 1
        echo "Metacity started (PID: $DESKTOP_PID)"
    fi
fi

# Start GNOME settings daemon for proper theming
if command -v /usr/libexec/gsd-xsettings &> /dev/null; then
    echo "Starting GNOME settings daemon..."
    /usr/libexec/gsd-xsettings &
fi

# Prepare desktop shell config so the custom stack reads more like WhiteSur.
echo "Preparing desktop shell theme..."
prepare_theme_dirs
desktop_wallpaper=""
if command -v convert &> /dev/null; then
    convert -size ${SCREEN_WIDTH}x${SCREEN_HEIGHT} gradient:'#77C4FF-#8B73FF' /tmp/background.png 2>/dev/null || true
    desktop_wallpaper="/tmp/background.png"
else
    for candidate in /usr/share/backgrounds/*.png; do
        if [ -f "$candidate" ]; then
            desktop_wallpaper="$candidate"
            break
        fi
    done
fi

if [ -n "$desktop_wallpaper" ]; then
    write_pcmanfm_config "$desktop_wallpaper"
    gsettings set org.gnome.desktop.background picture-uri "file://$desktop_wallpaper" 2>/dev/null || true
    gsettings set org.gnome.desktop.background picture-uri-dark "file://$desktop_wallpaper" 2>/dev/null || true
    gsettings set org.gnome.desktop.background picture-options 'zoom' 2>/dev/null || true
fi

write_tint2_config

# Start desktop icons manager
# Try PCManFM first (more reliable in containers), then nemo
DESKTOP_MANAGER_STARTED=false

if command -v pcmanfm &> /dev/null; then
    echo "Starting PCManFM desktop..."
    pcmanfm --desktop --profile default &
    sleep 1
    DESKTOP_MANAGER_STARTED=true
fi

if [ "$DESKTOP_MANAGER_STARTED" = false ] && command -v nemo &> /dev/null; then
    echo "Starting Nemo desktop..."
    gsettings set org.nemo.desktop show-desktop-icons true 2>/dev/null || true
    nemo-desktop &
    sleep 1

    if [ -n "$desktop_wallpaper" ] && command -v feh &> /dev/null; then
        feh --bg-fill "$desktop_wallpaper" 2>/dev/null || true
    elif command -v xsetroot &> /dev/null; then
        xsetroot -solid "#BFD7F5"
    fi
fi

# Start Nautilus file manager daemon (GNOME's file manager, used by xdg-open)
if command -v nautilus &> /dev/null; then
    echo "Starting Nautilus daemon..."
    nautilus --daemon &
fi

# Start tint2 panel/taskbar
if command -v tint2 &> /dev/null; then
    echo "Starting tint2 panel..."
    tint2 -c "$HOME/.config/tint2/tint2rc" &
    sleep 1
fi

# Enable accessibility
gsettings set org.gnome.desktop.interface toolkit-accessibility true 2>/dev/null || true

# Match OSWorld's desktop power settings: never blank the screen and never
# auto-suspend the session.
gsettings set org.gnome.desktop.session idle-delay 0 2>/dev/null || true
gsettings set org.gnome.settings-daemon.plugins.power sleep-inactive-ac-type 'nothing' 2>/dev/null || true
gsettings set org.gnome.settings-daemon.plugins.power sleep-inactive-battery-type 'nothing' 2>/dev/null || true

# Apply the WhiteSur macOS-like theme if it was installed at build time.
whitesur_gtk_theme=""
for candidate in WhiteSur-Light WhiteSur WhiteSur-Dark; do
    if [ -d "/usr/share/themes/$candidate" ] || [ -d "$HOME/.themes/$candidate" ]; then
        whitesur_gtk_theme="$candidate"
        break
    fi
done

whitesur_icon_theme=""
for candidate in WhiteSur WhiteSur-dark; do
    if [ -d "/usr/share/icons/$candidate" ] || [ -d "$HOME/.local/share/icons/$candidate" ]; then
        whitesur_icon_theme="$candidate"
        break
    fi
done

if [ -n "$whitesur_gtk_theme" ]; then
    gsettings set org.gnome.desktop.interface gtk-theme "$whitesur_gtk_theme" 2>/dev/null || true
    gsettings set org.gnome.desktop.wm.preferences theme "$whitesur_gtk_theme" 2>/dev/null || true
fi

if [ -n "$whitesur_icon_theme" ]; then
    gsettings set org.gnome.desktop.interface icon-theme "$whitesur_icon_theme" 2>/dev/null || true
fi
gsettings set org.gnome.desktop.interface font-name 'Noto Sans 11' 2>/dev/null || true
gsettings set org.gnome.desktop.interface document-font-name 'Noto Sans 11' 2>/dev/null || true
gsettings set org.gnome.desktop.interface monospace-font-name 'Ubuntu Mono 13' 2>/dev/null || true

# Start xbindkeys for global keyboard shortcuts (Ctrl+Alt+T → gnome-terminal,
# etc.). Reads /root/.xbindkeysrc shipped in the image. Needs X + a WM to be
# up, so we start it late. We don't run gsd-media-keys because it requires a
# system D-Bus which isn't present in the container.
if command -v xbindkeys &> /dev/null; then
    echo "Starting xbindkeys..."
    xbindkeys &
fi

# NOTE: intentionally NOT starting a socat 1337<->9222 forwarder here.
# OSWorld chrome tasks launch Chrome directly with --remote-debugging-port=1337
# and their own task config adds `socat tcp-listen:9222,fork tcp:localhost:1337`
# to expose DevTools on 9222. If we also ran a reverse forwarder on 1337,
# the two socats form an exponential fork-loop (any probe to 1337 or 9222
# spawns a new socat fork via the peer, back and forth) and OOM-kill the
# pod within seconds. See debugging notes from 2026-04-21.

# Background memory/process watcher. Writes to /tmp/memdump.txt AND stdout so
# the data survives an OOM-kill (kubectl logs --previous sandbox-<id> retrieves
# the pre-restart stdout). Disable by setting MEMDUMP_ENABLE=0.
if [ "${MEMDUMP_ENABLE:-1}" = "1" ]; then
    (
        while sleep 2; do
            ts=$(date --iso-8601=seconds)
            {
                echo "=== memdump $ts ==="
                free -m | awk 'NR<=2{print}'
                echo "socat=$(pgrep -c socat 2>/dev/null || echo 0) chrome=$(pgrep -c chrome 2>/dev/null || echo 0) python=$(pgrep -c python 2>/dev/null || echo 0)"
                ps -eo pid,rss,comm --sort=-rss | head -10
            } | tee -a /tmp/memdump.txt
        done
    ) &
    echo "memdump watcher started (PID $!); tailing to /tmp/memdump.txt + stdout"
fi

# Give services time to initialize
sleep 2

echo ""
echo "Desktop environment ready!"
echo "============================================"
echo "Desktop: GNOME (same as OSWorld VMs)"
echo "Theme: WhiteSur"
echo "Resolution: ${SCREEN_WIDTH}x${SCREEN_HEIGHT}"
echo ""
echo "Installed applications:"
echo "  - Chromium (with remote debugging on port 9222)"
echo "  - LibreOffice (Writer, Calc, Impress)"
echo "  - GIMP"
echo "  - VLC (HTTP interface on port 8080)"
echo "  - Nautilus File Manager"
echo "  - GNOME Terminal"
echo ""
echo "Starting FastAPI server on port 5000..."
echo "============================================"

# Handle shutdown gracefully
cleanup() {
    echo ""
    echo "Shutting down..."
    pkill -f socat 2>/dev/null || true
    pkill -f gnome 2>/dev/null || true
    pkill -f mutter 2>/dev/null || true
    pkill -f metacity 2>/dev/null || true
    pkill -f nautilus 2>/dev/null || true
    [ -n "$DESKTOP_PID" ] && kill $DESKTOP_PID 2>/dev/null || true
    kill $XVFB_PID 2>/dev/null || true
    exit 0
}

trap cleanup SIGTERM SIGINT

# Start the FastAPI server
# Match the official OSWorld service semantics, which runs with
# WorkingDirectory=/home/user. App launches and relative commands inherit this.
export PYTHONPATH="/app${PYTHONPATH:+:$PYTHONPATH}"
cd "$HOME"
exec python3 -m uvicorn main:app --host 0.0.0.0 --port 5000
