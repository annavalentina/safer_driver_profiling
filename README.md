# Daily driver profiling

Use Python 3.10 and install dependencies with `python -m pip install -r requirements.txt`.
Obtain the trusted model files `tcn.pt`, `metrics.json` and `normalization.npz`
and place them in `models/driving/` before running locally or building an image.

Copy `safer.properties.example` to `safer.properties` on a fresh checkout.
Set the database connection and source table. Leave `profile.daily.table`
empty to skip database writes. Run `python profile_drivers.py` from this directory.



