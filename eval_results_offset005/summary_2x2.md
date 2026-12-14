# Offset experiment

Fixed weight is a historical reference at zero offset only. MAZ is averaged equally over cohorts. RF scores use all synthetic images per dataset and arm. BH correction is across all new feature tests per method. Diversity is median pairwise Euclidean distance scaled by real cohort SD and divided by sqrt(63).

|Dataset and arm|Offset|MAZ71|MAZ63|Family MAZ|Acc71|Acc64|Acc63|F1 63|MAE 63|R2 63|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|ds1_dynamic|0.00|1.3279|1.0281|1.1049|0.5808|0.6550|0.6658|0.6179|12.5736|0.6896|
|ds1_dynamic|0.05|0.7424|0.7162|0.6661|0.6867|0.6867|0.6100|0.6052|10.2604|0.7905|
|ds1_fixed|0.00|4.0955|3.7351|3.3196|0.2000|0.2208|0.2300|0.1536|25.9838|-0.4523|
|ds1_unconstrained|0.00|1.2457|0.9457|1.0026|0.5408|0.6108|0.6217|0.5833|12.0886|0.6762|
|ds1_unconstrained|0.05|0.6913|0.6763|0.6738|0.6825|0.6808|0.6408|0.6306|8.5484|0.8608|
|ds2_dynamic|0.00|1.1715|0.7236|0.8584|0.7183|0.7950|0.8100|0.7989|3.2004|0.9717|
|ds2_dynamic|0.05|0.7609|0.6145|0.5762|0.8300|0.8800|0.8867|0.8837|3.6874|0.9444|
|ds2_fixed|0.00|4.3965|3.8947|3.7206|0.2117|0.1917|0.2217|0.1842|25.7904|-0.4537|
|ds2_unconstrained|0.00|1.1151|0.7535|0.8779|0.7900|0.8133|0.8167|0.7920|2.9511|0.9737|
|ds2_unconstrained|0.05|0.7829|0.6427|0.6246|0.8367|0.8683|0.8717|0.8666|3.8213|0.9345|

Retry substitutions at offset 0.05: 0 of 3600. See generation_log.csv for actual seeds.
