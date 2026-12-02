
import sys

from validate import *
from menu import *
from downloader import *

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")


check_windows()
check_dlp_installed()
wd = get_CWD()



try:
    while True:
        choice = show_menu()
        if choice == "1":
            url = input("Enter video URL: ")
            download_video(url)
        elif choice == "2":
            url = input("Enter audio URL: ")
            download_audio(url)
        elif choice == "3":
            url = input("Enter transcript URL: ")
            download_transcript(url, PLAIN)
        elif choice == "4":
            url = input("Enter transcript URL: ")
            download_transcript(url, PARAGRAPH)
        elif choice == "5":
            url = input("Enter transcript URL: ")
            download_transcript(url, SECONDS)
        elif choice == "6":
            url = input("Enter transcript URL: ")
            download_transcript_pdf(url)
        elif choice == "7":
            url = input("Enter video URL: ")
            download_presentation_pdf(url)
        elif choice == "8":
            url = input("Enter video URL: ")
            download_presentation_pdf_embed(url)
        elif choice == "9":
            import test_gpu
            try:
                test_gpu.main()
            except (RuntimeError, FileNotFoundError) as e:
                print(f"GPU test failed: {e}")
        elif choice == "10":
            url = input("Enter playlist URL: ")
            download_playlist_presentations_ask(url)
        elif choice == "0":
            break
        else:
            print("Invalid choice. Please try again.")
except KeyboardInterrupt:
    print("\nExiting...")
