import os

# The web tests post many letters in a few seconds; the rate limit has its own test.
os.environ.setdefault("DENIALPATH_RATE_LIMIT", "0")
