import platform
import subprocess

def check_windows() :
    if (platform.system() == "Windows") :
        print("great you're on windows")
        return True
    else :
        f_string = f"sorry we only support windows rn check the readme for {platform.system()}"
        print(f_string)
        return False



def check_dlp_installed() :
        res = int(subprocess.run(["powershell","yt-dlp --version"],capture_output=True,text=True).returncode == 0)
        # print(res)
        print("and dlp is installed..." if res else "well go install dlp first..")
        return res

#pwd returns sth in this format:

# ```
# PS C:\Users\lain\Desktop\ESPRIT-AI\NO-AI\APP> pwd
#
# Path                                     
# ----                                     
# C:\Users\lain\Desktop\ESPRIT-AI\NO-AI\APP
#
# ```

#so we only need the last line of the output to get the current working directory


def get_CWD() :
    cwd = subprocess.run(["powershell","pwd"],capture_output=True,text=True).stdout.strip().split("\n")[-1]
    print(f"current working directory is: {cwd}")
    return cwd