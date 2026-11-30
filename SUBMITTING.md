# Submitting a model

Anyone can add a simulator to the leaderboard. The submitter runs the model. This repository only scores the output.

## Steps

1. Read the scenario files in `scenarios/`. Each one defines compartments, species, initial amounts, processes, parameters, and the output time grid.
2. Run the model on every scenario it can represent. Skipped scenarios count as not passed.
3. Write the results as two CSV tables.

   `stocks.csv`: columns `scenario`, `time`, `compartment`, `species`, `amount` (mol), on the time grid of each scenario.

   `boundary.csv`: columns `scenario`, `time`, `species`, `cumulative` (mol). The cumulative net import of each species across the system boundary. Required for the open scenarios, `s4_import_with_loss` and `s7_recirculating_biofilter`.

4. Check the tables locally:

   ```
   python -m blssbench stocks.csv --boundary boundary.csv --model "My model"
   ```

5. Add a directory `submissions/<short-name>/` with the two tables and a `meta.json`:

   ```json
   {
     "model": "Name of the simulator",
     "version": "Version that produced the results",
     "submitter": "Person or group",
     "url": "https://where.the.model.lives",
     "notes": "One or two sentences on how the scenarios were run."
   }
   ```

6. Rebuild the page with `python -m blssbench.leaderboard` and open a pull request.

## Rules

- Report what the model produced. Do not fit parameters to the reference solutions. The parameters are fixed by the scenario files.
- State the solver and tolerances in `notes` when they differ from the model defaults.
- A submission can be updated at any time with a new version.

## Scoring

Accuracy is the largest normalized root-mean-square error over all series in a scenario. Conservation is the largest relative element residual in the submitted output. A scenario passes at accuracy of 1e-3 or better and conservation of 1e-6 or better. See `src/blssbench/score.py`.
