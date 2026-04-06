import os
import sys
import json
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from training.train_ssl import train_ssl
from training.run_exploration import run_random, run_curious
from training.eval_fewshot import eval_fewshot
from utils.metrics import generate_all_plots, print_report
from utils.profiling import profile_snapshot, Timer


def load_config(path="./configs/default.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    print("=" * 60)
    print("  FRUGAL AGI — Pipeline complet")
    print("  SSL + Curiosite + Memoire + Few-Shot")
    print("=" * 60)

    cfg = load_config("./configs/default.yaml")
    os.makedirs(cfg["results_dir"], exist_ok=True)
    os.makedirs(cfg["checkpoint_dir"], exist_ok=True)
    os.makedirs(cfg["log_dir"], exist_ok=True)
    os.makedirs(os.path.dirname(
        cfg["memory_save_path"]), exist_ok=True)

    profile_snapshot("demarrage")

    print("\n[ETAPE 1/3] Entrainement SSL")
    with Timer("SSL total"):
        model, ssl_history = train_ssl(cfg)
    profile_snapshot("apres SSL")

    print("\n[ETAPE 2/3] Exploration MiniGrid")
    n_steps = cfg["exploration_steps"]
    with Timer("Exploration aleatoire"):
        results_random = run_random(cfg, n_steps=n_steps)
    with Timer("Exploration curieuse"):
        results_curious = run_curious(cfg, n_steps=n_steps)

    exploration_results = {
        "random": results_random,
        "curious": results_curious,
    }
    out_path = os.path.join(cfg["results_dir"],
                            "exploration_results.json")
    with open(out_path, "w") as f:
        json.dump(exploration_results, f, indent=2)
    profile_snapshot("apres exploration")

    print("\n[ETAPE 3/3] Evaluation Few-Shot")
    with Timer("Few-shot eval"):
        fewshot_results = eval_fewshot(cfg)
    profile_snapshot("apres few-shot")

    print_report(ssl_history, exploration_results,
                 fewshot_results)
    generate_all_plots(cfg["results_dir"])

    print("\n  Pipeline termine avec succes !")
    print(f"  Resultats dans : {cfg['results_dir']}/")


if __name__ == "__main__":
    main()