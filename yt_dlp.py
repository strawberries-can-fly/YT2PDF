def download_video(url):
    import subprocess
    subprocess.run(["yt-dlp", url])

def download_audio(url):
    import subprocess
    subprocess.run(["yt-dlp", "-x", "--audio-format", "mp3", url])

def download_transcript(url):
    import subprocess
    #this is not a gud format , can we fix it
    #we can use --sub-format to specify the format
    #i want it in txt for now
    subprocess.run(["yt-dlp", "--write-auto-sub", "--sub-lang", "en", "--sub-format", "txt", "--skip-download", url])