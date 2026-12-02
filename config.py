"""Settings shared by the downloader modules."""

import shutil

# YouTube sometimes answers yt-dlp with "Sign in to confirm you're not a bot".
# If that happens, let yt-dlp borrow your browser's login by naming the browser
# here, e.g. "firefox", "chrome" or "edge" (Firefox is the most reliable on Windows).
# Set to None to disable, or specify the browser name as a string.
COOKIES_FROM_BROWSER = "firefox"  # or "chrome", "edge", None


def ytdlp_cmd():
    """The yt-dlp command, with the cookie option added when configured."""
    cmd = ["yt-dlp"]
    if COOKIES_FROM_BROWSER:
        cmd += ["--cookies-from-browser", COOKIES_FROM_BROWSER]
    if not shutil.which("deno") and shutil.which("node"):
        cmd += ["--js-runtimes", "node"]
    return cmd
