"""Synthetic two-longitude light curves; no network or GUI required."""
from pathlib import Path
import numpy as np
import pandas as pd
import GHOST_V0_3 as g


def demo():
    out = Path("demo_output")
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    records = []
    settings = g.FitSettings(pmin=1, pmax=8)
    for index, sector in enumerate([6, 33, 60, 87]):
        t = np.arange(0, 27, 1/48)
        phase = 2*np.pi*t/5
        a, b = ((.003,.014) if index < 2 else (.014,.003))
        flux = 1 - a*np.cos(phase) - b*np.cos(2*phase) + rng.normal(0,.0009,t.size)
        path = out / f"Demo_s{sector:04d}.csv"
        pd.DataFrame(dict(time=t,flux=flux,flux_err=.0009)).to_csv(path,index=False)
        _, analysis = g.calculate_period_analysis(g.load_lightcurve(str(path)),settings,"all","LS,GLS,FFT")
        records.append(dict(path=str(path),metadata=g.LCMetadata("Synthetic star",str(sector),"demo"),analysis=analysis))
    rows, _, stars = g.build_batch_tables(records,"final_averaged_prot","median")
    rows.to_csv(out/"estimates.csv",index=False)
    stars.to_csv(out/"stars.csv",index=False)
    fig = g.Figure(figsize=(10,6))
    g.draw_distribution(fig,rows,stars.iloc[0])
    fig.savefig(out/"distribution.png",dpi=110)
    print(stars[["prot","prot_std","n_sectors_used","n_measurements"]])


if __name__ == "__main__":
    demo()
