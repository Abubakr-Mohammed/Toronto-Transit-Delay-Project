# TTC Transit Delay Study

I take the TTC, and like a lot of riders I have a theory about why delays happen. Bad weather and big game nights downtown, surely. So I decided to check whether the data actually backs that up.

This project uses about three years of TTC subway delay records, from January 2024 to October 2026. I joined them with hourly Toronto weather and a calendar of major city events that I built myself, then asked two questions:

1. Can we predict how many minutes a logged incident will last?
2. Can we predict whether an incident will run over 5 minutes?

The short answer surprised me a bit. Delay minutes are mostly unpredictable from this kind of data. Whether a delay turns severe is a little more predictable. Weather helps a small amount. Major events, the thing I was most confident about going in, basically do not matter at all.

One thing worth saying up front: the TTC dataset records how long a logged incident lasts. It does not measure crowding or whether your trip arrives late. Events might pack the trains without making incidents last longer, and this project cannot see that either way.

## What I found

Snow does make a difference, just not a dramatic one. Incidents logged while it was snowing averaged 2.78 minutes, compared to 2.48 minutes when it was not snowing. That is a raw average though, so it does not prove snow causes longer delays. The modelling step is where I tested that more carefully.

Events were the real surprise. During event hours, incidents averaged 2.40 minutes, compared to 2.53 minutes outside event hours. If anything, delays were slightly shorter when something big was happening in the city. I checked this two different ways, once by comparing averages directly and once through the models, and both agreed. A well tested "no effect" is still a finding, even if it is not the one I expected.

For predicting delay minutes, simple beat fancy. Linear Regression was my best model, with an RMSE of 5.26 against a baseline of 5.41. Random Forest actually did worse than the baseline at 5.91. It overfit to rare extreme delays in the training data, and RMSE punishes those big misses hard. Overall the best model only explained about 4% of the variation, so most of what makes one incident last 2 minutes and another last 20 is not in these features.

Predicting whether a delay goes over 5 minutes worked better. Logistic Regression reached a ROC AUC of 0.724 and Random Forest reached 0.714, where 0.5 is a coin flip. Modest, but real. I did not use accuracy for this task because it lies: only 8.9% of test incidents ran over 5 minutes, so a model that always guesses "no" scores 91.1% while learning absolutely nothing.

![Model comparison vs baseline](reports/figures/model_comparison.png)

![Ablation: what weather and events add](reports/figures/ablation.png)

## The data

The delay records come from TTC Open Data through Toronto Open Data. The weather comes from the Open-Meteo API, hourly for Toronto, and I joined it to each incident by date and hour. Every incident found its matching hour, so coverage was 100%.

The events calendar was the most manual part. I pulled Blue Jays, Maple Leafs, Raptors and Toronto FC games from league APIs, then compiled large concerts and festival days like the CNE, TIFF, Pride, Caribana and Nuit Blanche by hand. In total I ended up with 697 events across 565 event days. I defined the event window as 2 hours before the start to 1 hour after the end, to cover people travelling to and from the venue.

Cleaning took the raw data from 77,149 rows down to 77,032. I removed 83 exact duplicates and 34 incidents over 3 hours, since a handful of extreme values like that distort averages and RMSE. I also standardized the line names, which had 49 different spellings for what is really 6 lines. Most incidents in the cleaned data have zero delay, and 13.1% run over 5 minutes.

## How I modelled it

I split the data by time instead of randomly: train on January 2024 to August 2026, test on September to October 2026. A random split would let future incidents leak into training and make the scores look better than they really are. Predicting tomorrow using only yesterday is the honest setup.

Before any real model, I built baselines. For delay minutes, always guess the average. For over 5 minutes, always guess no. A model only proves something if it can beat the dumb guess, and the baselines are also how I caught accuracy being misleading.

Then I ran Linear and Logistic Regression, followed by Random Forest. I also tried XGBoost, but it would not load on my Mac because of a missing OpenMP library. It turned out not to matter for the conclusions, so I left it out rather than fight my laptop.

The part I am happiest with is the ablation. I added one feature group at a time, base features first, then weather, then events, and watched the score each time. Weather helped a little, taking Random Forest AUC from 0.686 to 0.711. Events moved it to 0.714, which is basically nothing. That is what confirmed the events finding from earlier.

A couple of deliberate exclusions. I left out Min Gap because it is only known after an incident ends, so using it would be cheating. I also left out the delay cause codes. They might be known when an incident is logged, but it was borderline enough that I would rather test that separately than risk leakage.

For metrics, I used RMSE for delay minutes because being off by 20 minutes is much worse than being off by 2, and RMSE reflects that. For the over 5 minutes task I used ROC AUC, which measures ranking quality: pick one random incident that went over 5 minutes and one that did not, and it tells you how often the model ranks the severe one as riskier.

![Top feature importances](reports/figures/feature_importances.png)

The chart above shows what the full Random Forest relied on most. One caution: Random Forest importance favours continuous features, so weather variables rank high partly by construction. I would treat this as a hint, not proof.

## Results

| Task | Model | Score | Baseline |
|---|---|---|---|
| Delay minutes (RMSE, lower is better) | Linear Regression | 5.26 | 5.41 |
| Delay minutes | Random Forest | 5.91 | 5.41 |
| Delay over 5 min (ROC AUC, higher is better) | Logistic Regression | 0.724 | 0.500 |
| Delay over 5 min | Random Forest | 0.714 | 0.500 |

The full results, including the ablation, are in [reports/model_results.csv](reports/model_results.csv).

## Limitations

The biggest one is what the data measures. Incident duration is not the same as passenger delay, and it says nothing about crowding. If events mostly affect how full trains are, this dataset would never show it.

I also left station out as a feature. There are over 1,400 station spellings in the raw data, which was too messy for a first pass. Encoding the busiest stations properly is probably the most promising next experiment, along with testing whether the delay cause codes can be used without leaking.

My events calendar only covers major sports, large concerts and big festivals. Smaller events are missing, and it is possible they matter in aggregate even if the big ones do not.

Finally, my test months ran milder than average. September and October 2026 had a mean delay of 1.82 minutes with 8.9% of incidents over 5 minutes, so the scores might look a bit different in the middle of winter.

## How to run it

```bash
pip install pandas scikit-learn matplotlib
python load_ttc_data.py
python clean_ttc_data.py
python eda_ttc_data.py
python join_weather.py
python build_events.py
python train_models.py
python make_charts.py
```

Raw TTC downloads go in data/raw, generated datasets land in data/processed, and results and figures end up in reports.

## About this project

This was my first machine learning project. I built it with AI assistance, ran and verified every step myself, and spent most of my effort on understanding the methodology: baselines, leakage, honest metrics, and reporting a null result plainly when that is what the data showed. The events result was not what I expected when I started, and honestly that is what made the project worth doing.
