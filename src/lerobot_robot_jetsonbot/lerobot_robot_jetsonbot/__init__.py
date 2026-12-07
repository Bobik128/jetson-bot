# Always import configs so RobotConfig subclasses register with lerobot
# from .config_jetsonbot import JetsonBotClientConfig, JetsonBotConfig
# from .jetsonbot import JetsonBot
# from .jetsonbot_client import JetsonBotClient
# from .shared.esp32_link import ESP32Link

# Optional: do not import hardware-dependent modules at package import time
# Users can import these explicitly when needed.
# from .jetsonbot import JetsonBot
# from .jetsonbot_client import JetsonBotClient

# from .config_jetsonbot_client import JetsonBotClientConfig
# from .jetsonbot_client import JetsonBotClient

# __all__ = [
#     "JetsonBotClient",
#     "JetsonBotClientConfig",
# ]

# Main robot
from .config_jetsonbot import JetsonBotConfig
from .jetsonbot import JetsonBot

# Remote client
from .config_jetsonbot_client import JetsonBotClientConfig
from .jetsonbot_client import JetsonBotClient

__all__ = [
    "JetsonBot",
    "JetsonBotConfig",
    "JetsonBotClient",
    "JetsonBotClientConfig",
]
