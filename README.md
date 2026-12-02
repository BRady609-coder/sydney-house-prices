\# Sydney house price prediction



Predict the sale price of a property in Mosman, Marrickville, or Bankstown from suburb, property type, bedrooms, and bathrooms.



506 sold listings. The typical sale is $1.26 million. A few expensive houses pull the average up to $1.91 million, including one sale at $23 million.



\## Result



Judged on 102 sales the model did not see during training.



| Model | Typical error | Average error | Impossible prices |

|---|---:|---:|---:|

| Guess the suburb's typical price | $537,000 | $1,205,000 | 0 |

| Straight line on dollars | $507,000 | $931,000 | 3 |

| Straight line on log(price) | $154,000 | $658,000 | 0 |



The log-price model is the one kept. $154,000 is about 12% of the typical sale in this file. Fitting a straight line to the dollar price barely beat guessing the suburb, and it predicted three negative prices.



!\[Predicted vs actual](outputs/predicted\_vs\_actual.png)



Sales under about $4 million sit near the line. The $23 million sale is predicted at about $5 million, and that one point stretches the chart. Suburb, bedrooms, and bathrooms cannot price a luxury house.



\## Why log(price)



Sale prices are skewed. A $500,000 miss on a Bankstown apartment is a different kind of error from a $500,000 miss on a Mosman house. Training on log(price) treats a percentage miss more evenly, then converts the prediction back to dollars. Every prediction stays positive.



\## What was left out



\- Address is unique to each sale.

\- Land size is missing on 248 of 506 rows, mostly apartments.

\- Parking is missing on 81 rows. A blank is not zero spaces.

\- Studio, duplex, retirement, and semi-detached have 1–8 sales each, so they are grouped as Other.



\## Data



Sold listings for Mosman, Marrickville, and Bankstown, from the public file in \[ananttripathi/sydney-housing-predictor](https://github.com/ananttripathi/sydney-housing-predictor). The raw CSV is not in this repo.



```bat

mkdir data\\raw

curl -L -o data\\raw\\sold.csv "https://raw.githubusercontent.com/ananttripathi/sydney-housing-predictor/main/mosman\_marrickville\_bankstown\_sold.csv"

