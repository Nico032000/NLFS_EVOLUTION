import argparse
import pickle
import numpy as np
import __main__

import run_evolution_with_tensorboard
from run_evolution_with_tensorboard import EnhancedGeneticAlgorithm

__main__.EnhancedGeneticAlgorithm = EnhancedGeneticAlgorithm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt_path",
        type=str,
        required=True,
        help="Path to GA checkpoint, e.g. nas_loss_vit_big/nas_loss_vit_big_init",
    )
    parser.add_argument(
        "--out_csv",
        type=str,
        default="vit_top10_ga.csv",
        help="Output CSV file to write top-10 losses",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=10,
        help="How many best candidates to export",
    )
    args = parser.parse_args()

    print(f"Loading GA checkpoint from: {args.ckpt_path}")
    with open(args.ckpt_path, "rb") as f:
        ga = pickle.load(f)

    print(f"Population size: {len(ga.gen)}, fitness entries: {len(ga.fitness)}")

    fitness = np.array(ga.fitness, dtype=float)
    # Sort descending by fitness
    idxs = np.argsort(-fitness)[: args.top_k]

    print(f"Writing top {len(idxs)} candidates to: {args.out_csv}")
    with open(args.out_csv, "w") as fout:
        # CSV header
        fout.write(
            "rank,model_id,ga_fitness,best_train_acc,best_val_acc,"
            "final_train_acc,final_val_acc,best_val_loss,equation\n"
        )

        for rank, i in enumerate(idxs, start=1):
            loss_obj = ga.gen[i]
            fit = float(fitness[i])
            msg = getattr(loss_obj, "msg", "").replace("\n", " ")
            hist = getattr(loss_obj, "hist", {})

            best_train_acc = hist.get("best_train_acc", "")
            best_val_acc = hist.get("best_val_acc", "")
            final_train_acc = hist.get("final_train_acc", "")
            final_val_acc = hist.get("final_val_acc", "")
            best_val_loss = hist.get("best_val_loss", "")

            # Print to screen
            print("=" * 80)
            print(f"Rank {rank}, index {i}, GA fitness (val acc) = {fit:.4f}")
            print("Equation:", msg)
            print("History:", hist)

            # Write one CSV line
            fout.write(
                f"{rank},{i},{fit},"
                f"{best_train_acc},{best_val_acc},{final_train_acc},{final_val_acc},{best_val_loss},"
                f"\"{msg}\"\n"
            )

    print("Done.")


if __name__ == "__main__":
    main()
