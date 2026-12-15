# TTC delay EDA summary

- Rows: 77,032 incidents, 2024-01-01 to 2026-10-31
- Min Delay: mean 2.50 min, median 0 min, max 180 min
- Zero-delay incidents: 65.4% of rows
- Delays over 5 minutes: 13.1% of rows (10,053 incidents) - this is Task B's target
- Worst weekday hour by mean delay: 05:00 (4.19 min mean)

## By line

```
                      incidents  mean_delay  total_delay
Line                                                    
Line 1                    39798        2.68       106488
Line 2                    33046        2.36        77897
Line 4                     2879        2.73         7864
Line 1/Line 2              1018        0.00            0
Line 1/Line 2/Line 4         15        0.00            0
Line 3                        9        0.00            0
```

## Top 10 stations by total delay minutes

```
            incidents  mean_delay  total_delay
Station                                       
ST GEORGE        2306        2.79         6440
KIPLING          2648        2.29         6065
KENNEDY          2901        1.95         5660
EGLINTON         1867        3.00         5610
BLOOR            3224        1.71         5529
FINCH            2704        1.91         5153
WILSON           1418        3.43         4860
DAVISVILLE       1089        3.82         4159
SPADINA          1826        2.17         3968
WARDEN           1358        2.81         3820
```

Note: some Station values are free-text track descriptions kept from cleaning - check names before quoting them.
