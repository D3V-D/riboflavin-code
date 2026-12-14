# DS1 and DS2 noise offset pilot

100 matched seeds (42-141), guidance 7.5, 30 steps. Accuracy in percent. Lower MAZ is better. Both diversity ratios target 1.

Equal cohort weights. Texture combines Gabor features excluding means with local texture and frequency features. Distance uses 63 real-standardized descriptors.

## Summary

|subset|offset|rf63|rf71|balanced|texture|maz71|maz63|area_sd|diversity|
|---|---|---|---|---|---|---|---|---|---|
|failure|0.000|77.000|78.625|0.727|0.552|0.736|0.614|0.724|0.755|
|failure|0.025|24.500|38.750|0.687|0.741|0.682|0.687|0.363|0.787|
|failure|0.050|14.500|27.000|0.741|0.823|0.746|0.769|0.350|0.818|
|guardrail|0.000|71.500|53.000|1.121|0.993|1.821|1.046|2.763|1.288|
|guardrail|0.025|93.167|79.667|0.535|0.427|0.800|0.482|1.297|0.858|
|guardrail|0.050|95.167|93.333|0.423|0.436|0.677|0.423|0.917|0.827|

## By Arm

|subset|arm|offset|rf63|rf71|balanced|texture|maz71|maz63|area_sd|diversity|
|---|---|---|---|---|---|---|---|---|---|---|
|failure|dynamic|0.000|77.000|78.750|0.704|0.541|0.715|0.595|0.671|0.753|
|failure|dynamic|0.025|27.750|39.500|0.671|0.696|0.644|0.651|0.345|0.771|
|failure|dynamic|0.050|11.750|24.500|0.765|0.815|0.754|0.768|0.327|0.799|
|failure|unconstrained|0.000|77.000|78.500|0.750|0.563|0.757|0.633|0.776|0.756|
|failure|unconstrained|0.025|21.250|38.000|0.703|0.786|0.720|0.723|0.381|0.803|
|failure|unconstrained|0.050|17.250|29.500|0.718|0.831|0.738|0.769|0.373|0.837|
|guardrail|dynamic|0.000|67.333|44.333|1.474|1.252|2.200|1.348|3.358|1.486|
|guardrail|dynamic|0.025|94.333|90.000|0.419|0.370|0.689|0.393|1.233|0.855|
|guardrail|dynamic|0.050|93.667|93.667|0.353|0.458|0.648|0.399|0.875|0.818|
|guardrail|unconstrained|0.000|75.667|61.667|0.768|0.734|1.443|0.744|2.168|1.090|
|guardrail|unconstrained|0.025|92.000|69.333|0.651|0.484|0.911|0.571|1.360|0.860|
|guardrail|unconstrained|0.050|96.667|93.000|0.493|0.413|0.706|0.448|0.959|0.836|
