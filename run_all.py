import subprocess
import sys

EPOCHS = sys.argv[1] if len(sys.argv) > 1 else '400'
ETAS = ['1.0', '0.5', '0.2', '0.1', '0.05']

def run(*args):
    subprocess.run([sys.executable, *args, '--epochs', EPOCHS], check=True)

def main():
    run('train_cifar10.py', '--model', 'cnn')
    for eta in ETAS:
        run('train_cifar10.py', '--model', 'adder', '--eta', eta)
    run('plot.py')

if __name__ == '__main__':
    main()