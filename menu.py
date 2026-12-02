def show_menu():
    print("1. get video")
    print("2. get audio")
    print("3. get transcript (plain)")
    print("4. get transcript (timestamp per paragraph)")
    print("5. get transcript (timestamp every second)")
    print("6. get transcript (PDF with title & creator)")
    print("7. turn video into presentation (PDF with key frames + transcript)")
    print("8. turn video into presentation - EXPERIMENTAL embedding detector (GPU, needs ONNX model)")
    print("9. run GPU performance test (builds the test video's PDF and reports time)")
    print("10. turn a whole playlist into PDFs (one per video)")
    print("0. exit")
    choice = input("Enter your choice: ")
    return choice

def show_submenu(options):
    for i, option in enumerate(options, start=1):
        print(f"{i}. {option}")
    print("0. Back")
    choice = input("Enter your choice: ")
    return choice
