from pathlib import Path

RAW_DIR = Path("data/raw")

def main():
    print("Listing first few levels under data/raw...")
    for p in sorted(RAW_DIR.glob("*")):
        print(">", p)
        if p.is_dir():
            for sub in sorted(p.glob("*")):
                print("   -", sub)
            break 

if __name__ == "__main__":
    main()
