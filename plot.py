import argparse
import csv
import os
import sys
import matplotlib
matplotlib.use('Agg')  # save images without needing a screen
import matplotlib.pyplot as plt

# settings
parser = argparse.ArgumentParser()
parser.add_argument('--epochs', type=int, default=400)
args = parser.parse_args()

ETAS = [1.0, 0.5, 0.2, 0.1, 0.05]
RUNS = ['cnn'] + [f'adder_eta{eta}' for eta in ETAS]


def make_plot(runs, results, title, filename):
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(12, 4))
    for name, label in runs:
        rows = results[name]
        epochs = [int(r['epoch']) for r in rows]
        acc = [100 * float(r['test_acc']) for r in rows]
        loss = [float(r['train_loss']) for r in rows]
        ax_acc.plot(epochs, acc, label=f'{label} (final {acc[-1]:.2f}%)')
        ax_loss.plot(epochs, loss, label=label)

    ax_acc.set(xlabel='Epoch', ylabel='Test accuracy (%)')
    ax_loss.set(xlabel='Epoch', ylabel='Train loss')
    ax_acc.legend()
    ax_loss.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(f'plots/{filename}', dpi=150)
    plt.close(fig)

def main():
    # load results
    results = {}
    missing = []

    for name in RUNS:
        csv_path = f'results/{name}.csv'
        model_path = f'models/{name}.pth'
        if not (os.path.isfile(csv_path) and os.path.isfile(model_path)):
            missing.append(f'{name}: not trained or not finished')
            continue
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))
        if len(rows) != args.epochs:
            missing.append(f'{name}: {len(rows)} of {args.epochs} epochs')
            continue
        results[name] = rows

    if missing:
        print('Cannot plot yet:')
        print('\n'.join(missing))
        sys.exit(1)

    # make plots
    os.makedirs('plots', exist_ok=True)
    make_plot([('cnn', 'CNN'), ('adder_eta0.1', 'AdderNet')], results, 'AdderNet vs CNN (ResNet-20, CIFAR-10)', 'adder_vs_cnn.png')
    make_plot([(f'adder_eta{eta}', f'eta = {eta}') for eta in ETAS], results, 'AdderNet with different eta', 'eta_sweep.png')
    print('Saved plots to plots/')

if __name__ == '__main__':
    main()