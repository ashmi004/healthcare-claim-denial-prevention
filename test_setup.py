from utils.logger import get_logger
from utils.config import SOURCE_FILES

log = get_logger(__name__)

log.info("Testing setup...")

for name, path in SOURCE_FILES.items():
    log.info(f"{name} path: {path}")