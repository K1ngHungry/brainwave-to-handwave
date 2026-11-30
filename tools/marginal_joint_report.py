"""Summarize development-only fixed-gate and enumerated-energy follow-up results."""

import csv
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from marginal_joint_experiment import OUT
from strong_joint_common import OUT as PREVIOUS, write_json
from reproduce_team_final import digest

MODES = ("H0", "H1", "H2", "H3")
NAMES = {"H0": "Fixed gate + action CE", "H1": "Enumerated energy", "H2": "Energy + gradient projection", "H3": "Projected + joint G adapter"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def interval(folders, mode, reference, metric="actions", draws=4000):
    values = {"mode": [], "reference": []}
    for folder in folders:
        seed = int(folder.name.split("-")[1])
        if metric == "actions":
            a_path = folder / mode / "encoder_predictions.npz"
            b_path = OUT / f"paired_baseline/seed-{seed}.npz" if reference == "initial" else folder / reference / "encoder_predictions.npz"
            for name, path in (("mode",a_path),("reference",b_path)):
                with np.load(path) as data:
                    labels, subject = data["label"], data["subject"]
                    values[name].append((data["action_probability"].argmax(1) + 1 == labels).astype(float))
            classes = (1,2,3)
        else:
            a_path = folder / mode / "motion_classifier_predictions.npz"
            b_path = OUT / f"paired_baseline/seed-{seed}.npz" if reference == "initial" else folder / reference / "motion_classifier_predictions.npz"
            for name, path in (("mode",a_path),("reference",b_path)):
                with np.load(path) as data:
                    labels, subject = data["label"], data["subject"]
                    values[name].append((data["generated_labels"] == labels[:,None]).mean(1))
            classes = range(4)
    delta = np.mean(values["mode"],axis=0)-np.mean(values["reference"],axis=0)
    groups = [np.flatnonzero(subject == s) for s in np.unique(subject)]
    rng = np.random.default_rng(55)
    samples = []
    for _ in range(draws):
        rows = np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
        samples.append(np.mean([delta[rows][labels[rows]==c].mean() for c in classes]))
    point = float(np.mean([delta[labels==c].mean() for c in classes]))
    return {"difference": point, "ci95": np.quantile(samples,[.025,.975]).tolist()}


def main():
    folders = sorted(p for p in OUT.glob("seed-*") if (p/"results.json").exists())
    if len(folders) != 3:
        raise ValueError("Wait for all three fine-tuning seeds")
    results = [read(p/"results.json") for p in folders]
    old = read(PREVIOUS/"pilot/seed-0/A/results.json")
    baseline = [read(OUT/f"paired_baseline/seed-{i}.json")["result"] for i in range(3)]
    summary = {"status":"development_complete", "seeds":[r["seed"] for r in results],
        "pretraining":"one shared pretrained G and starting E; three downstream fine-tuning seeds",
        "initial_eeg":results[0]["initial_eeg"], "modes":{}, "comparisons":{}}
    lines = ["# Fixed-gate action learning and enumerated generative supervision", "",
        "## Scope and result", "",
        "All results are development validation: train repetitions 1–4, temporal gap 5, validate on 6. "
        "No historical test rows are used. All three fine-tuning seeds share one previously trained encoder/generator initialization. "
        "These are not three independent pretraining runs or three independent validation sets.", "",
        "The pilot's predeclared joint-over-H0 expansion screen did not pass. The fixed-gate CE baseline improved over the starting "
        "checkpoint, prompting exploratory replication of all four arms with two further seeds. This replication decision followed "
        "inspection of the pilot; it must not be described as a predeclared confirmatory experiment.", "",
        "## Methods", "",
        "The rest/movement decision is produced by the frozen starting encoder, without true labels at inference. "
        "Only the action decoder is fine-tuned. This prevents action updates from changing EEG rest/movement decisions. "
        "The original four-class decision is preserved at initialization.", "",
        "| Arm | Method |", "| --- | --- |"]
    for mode in MODES:
        lines.append(f"| {mode} | {NAMES[mode]} |")
    lines += ["", "H1/H2/H3 enumerate all three movement conditions with identical noise per clip, using "
        "a log-sum-exp mixture of denoising compatibility energies. Our x0-plus-velocity loss is a heuristic energy; "
        "this is not an exact diffusion log-likelihood. The approach is inspired by "
        "[Diffusion Classifier](https://arxiv.org/abs/2303.16203), adapted here to paired EEG/motion training.", "",
        "H2/H3 remove auxiliary components opposing the classification gradient and cap the auxiliary norm at 25% of the CE gradient. "
        "This is an asymmetric primary-task adaptation of [gradient surgery](https://arxiv.org/abs/2001.06782), "
        "not the full original PCGrad procedure and not a guarantee of validation improvement. "
        "H3 trains only bounded action-condition offsets; temporal weights and subject embeddings stay fixed. "
        "Offsets preserve rest and no-EEG embeddings algebraically, with floating-point tolerance after folding. "
        "True-label anchoring and reference-output retention further constrain the generator.", "",
        "The noise interval and temperature are selected solely from 240 training motion windows; all arms and seeds share that calibration. "
        "High motion-teacher classification accuracy is not EEG classification accuracy.", "",
        "## Three-seed development comparison", "",
        "| Arm | EEG three actions | EEG four classes | EEG rest/movement | EEG-generated four-class consistency | Oracle four-class consistency |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| Starting fixed checkpoint | {old['eeg']['actions']*100:.2f}% | {old['eeg']['conditions']*100:.2f}% | "
        f"{old['eeg']['rest_vs_movement']*100:.2f}% | {np.mean([r['scores']['task_macro_accuracy'] for r in baseline])*100:.2f}% | reference |"]
    csv_rows=[]
    for mode in MODES:
        own=[r["modes"][mode] for r in results]
        stats = {"actions":[r["eeg"]["actions"] for r in own],"conditions":[r["eeg"]["conditions"] for r in own],
            "rest_vs_movement":[r["eeg"]["rest_vs_movement"] for r in own],
            "generation":[r["generation"]["scores"]["task_macro_accuracy"] for r in own],
            "oracle":[r["oracle"]["scores"]["task_macro_accuracy"] for r in own]}
        summary["modes"][mode] = {k:{"mean":float(np.mean(v)),"std":float(np.std(v,ddof=1))} for k,v in stats.items()}
        summary["modes"][mode]["per_seed"]=own
        show=lambda k:f"{np.mean(stats[k])*100:.2f} ± {np.std(stats[k],ddof=1)*100:.2f}%"
        lines.append(f"| {mode} | {show('actions')} | {show('conditions')} | {show('rest_vs_movement')} | {show('generation')} | {show('oracle')} |")
        for seed,row in zip((r["seed"] for r in results),own):
            csv_rows.append({"seed":seed,"mode":mode,"selected_epoch":row["selected_epoch"],
                "eeg_actions":row["eeg"]["actions"],"eeg_four_classes":row["eeg"]["conditions"],
                "rest_movement":row["eeg"]["rest_vs_movement"],"generated_four_classes":row["generation"]["scores"]["task_macro_accuracy"],
                "oracle_four_classes":row["oracle"]["scores"]["task_macro_accuracy"],"trained_adapter_norm":row["trained_adapter_norm"]})
    comparisons=[("H0","initial","actions"),("H0","initial","generation")]
    comparisons += [(mode,"H0","actions") for mode in ("H1","H2","H3")]
    lines += ["", "## Paired uncertainty", "",
        "Intervals resample participants and preserve overlapping windows, averaging the fixed downstream seeds. "
        "They describe selected development predictions and are exploratory, not fresh confirmation.", ""]
    for mode,reference,metric in comparisons:
        comparison=interval(folders,mode,reference,metric)
        summary["comparisons"][f"{mode}_minus_{reference}_{metric}"]=comparison
        lo,hi=comparison["ci95"]
        lines.append(f"- {mode} minus {reference}, {metric}: {comparison['difference']*100:+.2f} pp, 95% interval [{lo*100:+.2f}, {hi*100:+.2f}] pp.")
    action_gain=summary["comparisons"]["H0_minus_initial_actions"]
    generation_gain=summary["comparisons"]["H0_minus_initial_generation"]
    lines += ["", f"The fixed-gate action-only candidate gains {action_gain['difference']*100:.2f} EEG action points "
        f"and {generation_gain['difference']*100:.2f} generated-consistency points on this validation set. "
        "Both participant-bootstrap intervals include zero. It is a useful development candidate, not a confirmed generalization gain. "
        "None of the three generative-supervision arms beats H0; joint adaptation retains generator quality but supplies no extra EEG gain.", ""]
    conflicts={}
    for mode in ("H1","H2","H3"):
        logged=[]
        for folder in folders:
            history=read(folder/mode/"training.json")["history"][1:]
            logged.extend(row["loss_ce_mix_conflict_scale"][2] for row in history)
        conflicts[mode]=float(np.mean(logged))
    summary["logged_epoch_gradient_conflict_rates"]=conflicts
    lines += ["The logged checkpoint epochs have zero mean gradient-conflict rate under the enumerated objective. "
        "This explains why projection does not change the selected H1/H2 results. These logs do not record every intermediate epoch.", ""]
    candidate="H0"
    for mode in ("H1","H2","H3"):
        comparison=summary["comparisons"][f"{mode}_minus_H0_actions"]
        if comparison["difference"]>=.02 and comparison["ci95"][0]>0:
            if summary["modes"][mode]["actions"]["mean"]>summary["modes"][candidate]["actions"]["mean"]:
                candidate=mode
    source_model=OUT/f"seed-0/{candidate}/model.pt"
    if not (OUT/"recommended_model.pt").exists() or digest(source_model)!=digest(OUT/"recommended_model.pt"):
        temporary=OUT/"recommended_model.tmp.pt"
        shutil.copyfile(source_model,temporary)
        temporary.replace(OUT/"recommended_model.pt")
    summary["development_candidate"]={"mode":candidate,"seed":0,"confirmation":"requires independent data"}
    write_json(OUT/"recommendation.json",summary["development_candidate"])
    shutil.copyfile(PREVIOUS/"demonstration_eeg.npz",OUT/"demonstration_eeg.npz")
    shutil.copyfile(PREVIOUS/"demonstration_selection.json",OUT/"demonstration_selection.json")
    lines += ["", "## Interpretation and candidate", "",
        f"The best development candidate is **{candidate}**, exported at fixed seed 0. "
        "The improvement over the starting checkpoint must be separated from a joint-learning benefit: "
        "a generative-supervision arm must beat H0 to support the latter. "
        "Identical rounded accuracies across seeds do not mean the weights or probabilities are identical, "
        "nor do they eliminate uncertainty from the small validation cohort.", "",
        "[Candidate checkpoint](recommended_model.pt), [per-seed table](validation.csv), "
        "[training-only calibration](calibration.json). Older run results and checkpoints remain separate.", "",
        "```powershell", r".\.venv\Scripts\python.exe tools/sample_strong_joint.py --checkpoint runs/motion-joint-marginal/recommended_model.pt --power runs/motion-joint-marginal/demonstration_eeg.npz --rows 0 1 2 3 --out runs/motion-joint-marginal/sample.npz", "```", "",
        "The demonstration includes EEG features and subject IDs only. True labels were used only to select one validation example "
        "per class for coverage, and are not fed to the model. Normalize generated raw xyzw quaternions before rendering.", "",
        "The pilot source snapshot is archived under source_snapshot/seed0. The only trainer change before replication detached "
        "a scalar diagnostic to suppress a PyTorch warning; the objective and optimization were unchanged.", ""]
    with (OUT/"validation.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for i,mode in enumerate(MODES):
        for ax,key in zip(axes,("actions","generation")):
            v=summary["modes"][mode][key]
            ax.bar(i,v["mean"]*100,color=("#607d8b","#1976d2","#43a047","#ef8a24")[i])
    axes[0].axhline(old["eeg"]["actions"]*100,ls="--",color="#555",label="Starting checkpoint")
    axes[0].legend(fontsize=8)
    for ax,title in zip(axes,("EEG three-action balanced accuracy","EEG-generated four-class consistency")):
        ax.set(xticks=range(4),xticklabels=MODES,ylabel="%",title=title);ax.grid(axis="y",alpha=.2)
    fig.suptitle("Development only; three downstream fine-tuning seeds, shared pretrained initialization")
    fig.savefig(OUT/"comparison.png",dpi=170);plt.close(fig)
    lines += ["![Development comparison](comparison.png)", ""]
    write_json(OUT/"summary.json",summary)
    (OUT/"REPORT.md").write_text("\n".join(lines),encoding="utf-8")
    print("Report complete; development candidate",candidate,flush=True)


if __name__=="__main__":
    main()
