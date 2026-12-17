# Halo network explorer

Shows how a halo network changes with the **mass cut** and the **linking length**.

## Run it
In PowerShell, from this folder:

    .venv\Scripts\python -m streamlit run app.py

It opens at http://localhost:8501. Press Ctrl+C in the terminal to stop it.
On another computer, first run `python -m venv .venv`, then
`.venv\Scripts\python -m pip install -r requirements.txt` (Python 3.11 or newer).

## Linking rule
1. **Mass cut:** keep halos with mass > the cut.
2. **Linking length:** join two kept halos if the distance between their centres is <= the linking length.

Lengths are **comoving Mpc** (150 Mpc box; the paper, arXiv:2511.22573, calls it comoving).
The reference is 11.8 Mpc = 8 Mpc/h with h = 0.678. Links do not cross the box edges unless you tick that option.

## CDF and LCC views
**CDF plots** and **LCC vs linking length** compare several runs. The catalogue chosen in the sidebar is the reference for the KS values.
"Same number of halos" keeps the N heaviest halos in every run. The camera icon on a plot saves it as a PNG.
Default runs, line colours and the LCC length range are in `config.toml`.

## Use other data
Edit `config.toml`: catalogue paths, column numbers or names, units, box size, starting values.
You can also load a file in the app and choose its columns there.

## Files
- `config.toml` - inputs, columns, units, limits
- `network.py` - calculations only
- `app.py` - the display
- `test_network.py` - checks against Anton's table

## Large catalogues
The summary numbers always use every selected halo. The picture draws a random selection when there are too many, and says so.
Above 3000 halos, harmonic centrality is shown for a random sample. Over 1 million links it is skipped, and settings that need over 5 million links are refused. Change these limits in `config.toml`.
