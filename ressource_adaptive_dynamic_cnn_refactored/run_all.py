import subprocess, sys

def run(module,*args):
    command=[sys.executable,"-m",module,*args]
    print("\n"+"="*70+"\nRUNNING: "+" ".join(command)+"\n"+"="*70)
    subprocess.run(command,check=True)

def main():
    run("src.evaluate")
    run("src.sweep")
    run("src.benchmark")

if __name__=="__main__": main()
