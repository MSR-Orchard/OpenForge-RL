class EnvError(Exception):
    """Base class for all exceptions in this module."""
    def __init__(self, *args, stage: str = 'unknown'):
        super().__init__(*args)
        self.stage = stage
        return