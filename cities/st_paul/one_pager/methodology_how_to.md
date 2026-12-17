# How the St. Paul land value tax model works

A step-by-step walk through the method in `cities/st_paul/model.ipynb`, using two example parcels: a
single-family home and a vacant lot. The example numbers are round but close to the St. Paul medians.

## The idea in one paragraph

Today a parcel's tax depends on its total value. Under a split-rate land value tax, the land part of
that value is taxed at a higher rate than the building part (4 to 1 in our runs). The district raises
exactly the same money as before. Parcels that are mostly land pay more; parcels that are mostly
building pay less.

```
market value ──> minus homestead exclusion ──> taxable market value
                                                     │
                                                     × class rate
                                                     ▼
                                              net tax capacity
                                             ┌───────┴────────┐
                                  land share │                │ building share
                                             ▼                ▼
                                    land tax capacity   building tax capacity
                                             │                │
                                     × land rate (4x)   × building rate (1x)
                                             └───────┬────────┘
                                                     ▼
                                                  new tax
```

## The two example parcels

| | Single-family home (owner lives there) | Vacant residential lot |
|---|---|---|
| Estimated market value (EMV) | $295,000 | $20,000 |
| Land value | $44,250 | $20,000 |
| Building value | $250,750 | $0 |
| Land share of value | 15% | 100% |

For reference, the median St. Paul homesteaded single-family home is about $294,000 with $40,000 of
land. The median vacant residential lot is about $18,000 to $23,000.

## Part 1. How the tax works today

### Step 1. Start with the assessor's value

The county assessor sets an estimated market value for each parcel and splits it into land and
building. Those are the numbers in the table above.

### Step 2. Take off the homestead exclusion

Minnesota lowers the taxable value of owner-occupied homes (Minn. Stat. 273.13, subd. 35):

- Home worth $95,000 or less: the exclusion is 40% of value.
- Home worth $95,000 to $517,200: the exclusion is $38,000 minus 9% of the value above $95,000.
- Home worth $517,200 or more: no exclusion.

For the home:

- Value above $95,000 = $295,000 − $95,000 = $200,000
- Exclusion = $38,000 − (9% × $200,000) = $38,000 − $18,000 = **$20,000**
- Taxable market value = $295,000 − $20,000 = **$275,000**

The vacant lot is not a homestead, so it gets no exclusion. Its taxable market value stays **$20,000**.

### Step 3. Multiply by the class rate to get net tax capacity

Each kind of property has a class rate. Taxable market value × class rate = net tax capacity.

| Property | Class rate |
|---|---|
| Homesteaded home | 1% up to $500,000, 1.25% above |
| Vacant residential land | 1.25% |
| Apartments (4+ units) | 1.25% |
| Commercial and industrial | 1.5% on the first $150,000, 2% above |

- Home: $275,000 × 1% = **$2,750**
- Vacant lot: $20,000 × 1.25% = **$250**

### Step 4. Multiply by the tax rate to get today's bill

The tax rate is the total levy divided by total tax capacity. In St. Paul, all the taxing bodies
together (city, county, schools and others) come to about 170% of tax capacity.

- Home: $2,750 × 170% = **$4,675**
- Vacant lot: $250 × 170% = **$425**
- Two-parcel total: **$5,100**

The exclusion is worth $340 a year to this homeowner (without it the bill would be $5,015).

In the model we do not rebuild these bills. We take each parcel's actual total tax and net tax
capacity from Ramsey County. The county's tax capacity already has the homestead exclusion taken out:
the formula above reproduces it within $1 for 98% of homesteaded single-family homes.

## Part 2. The land value tax

Treat the two parcels as a small district. The district must still raise $5,100.

### Step 5. Split each parcel's tax capacity into land and building

Land tax capacity = net tax capacity × land share of value. The rest is building tax capacity.

| | Home | Vacant lot | District total |
|---|---|---|---|
| Net tax capacity | $2,750 | $250 | $3,000 |
| Land share | 15% | 100% | |
| Land tax capacity | $412.50 | $250.00 | **$662.50** |
| Building tax capacity | $2,337.50 | $0.00 | **$2,337.50** |

Because we split tax capacity *after* the exclusion, the homestead exclusion carries through to the
new tax. It lowers the home's land part and building part in the same proportion.

### Step 6. Solve for the two rates

**6a. Define the total.** The district's tax is the sum of two pieces:

Total tax = (land rate × total land tax capacity) + (building rate × total building tax capacity)

**6b. Fill in what we know.**

$5,100 = (land rate × $662.50) + (building rate × $2,337.50)

**6c. Apply the 4:1 rule.** Land rate = 4 × building rate, so only one unknown is left:

$5,100 = (4 × building rate × $662.50) + (building rate × $2,337.50)

$5,100 = building rate × ($2,650 + $2,337.50)

$5,100 = building rate × $4,987.50

**6d. Solve.**

- Building rate = $5,100 ÷ $4,987.50 = **102.3%**
- Land rate = 4 × 102.3% = **409.0%**

These are close to the real citywide result (103.1% and 412.6%), because this two-parcel district has
about the same land share of tax capacity as the whole city (22.1% versus 21.7%).

### Step 7. Compute the new bills

| | Home | Vacant lot |
|---|---|---|
| Land tax capacity × 409.0% | $1,687 | $1,023 |
| Building tax capacity × 102.3% | $2,390 | $0 |
| **New tax** | **$4,077** | **$1,023** |
| Today's tax | $4,675 | $425 |
| Change | −$598 (−12.8%) | +$598 (+140.6%) |

Check: $4,077 + $1,023 = $5,100. The district raises the same money.

In the full model the median single-family home falls 14% and the median vacant parcel rises 146%.

### The rule of thumb

A parcel pays less if its land share is below the district's land share of tax capacity, and more if
it is above. Citywide that break-even is 21.7%. The home is at 15%, so it pays less. The lot is at
100%, so it pays much more.

## Part 3. The same example on market value (what SF 1422 lists)

SF 1422 does not list land tax capacity as a base. Its land base is land market value. Step 6b of the
notebook runs that version: skip Steps 2 and 3 and use market value directly.

- District land value = $44,250 + $20,000 = $64,250
- District building value = $250,750
- $5,100 = building rate × (4 × $64,250 + $250,750) = building rate × $507,750
- Building rate = **1.004%**; land rate = **4.018%**

| | Home | Vacant lot |
|---|---|---|
| Land value × 4.018% | $1,778 | $804 |
| Building value × 1.004% | $2,519 | $0 |
| **New tax** | **$4,296** | **$804** |
| Change from today | −$379 (−8.1%) | +$379 (+89.1%) |

Why it differs from Part 2: a market value base drops the homestead exclusion and the class rates.
The home loses its $20,000 exclusion, and the lot loses the higher 1.25% rate it pays today. In a
district that also has commercial property (taxed at up to 2% today), the same effect moves tax from
commercial property onto homes.

## Part 4. What the notebook does at full scale

| Step in `model.ipynb` | What happens | Result |
|---|---|---|
| 1 | Load Ramsey County parcels | 167,785 parcels |
| 3 | Keep St. Paul parcels that are taxable, not in a TIF district, and have tax capacity | 83,386 → 77,163 |
| 3b | Combine condo units into buildings and estimate their land value | 5,070 units → 344 buildings; 72,437 parcels |
| 4 | Assign property categories | 14 categories |
| 5 | Split tax capacity by land share; solve the 4:1 rates | Land 412.6%, building 103.1% |
| 6 | Summarize tax change by category | |
| 6b | Repeat Step 5 on market value | 4.86% on land, 1.21% on buildings |

Totals held fixed: $647.7 million in tax, $380.4 million in net tax capacity (21.7% of it land).

## Judgment calls

1. **The homestead exclusion is spread across land and building in proportion.** We split net tax
   capacity by land share. The alternative is to take the exclusion off the building first. For the
   example home that would make land tax capacity $442.50 instead of $412.50. Not run; a robustness
   check.
2. **The whole bill is one pot.** We reallocate each parcel's total tax, including the state general
   levy and fiscal disparities tax that only business property pays today.
3. **Condo land is estimated.** Ramsey County gives condo units a token $1,000 land value. We use the
   median land share of large apartment buildings in the same neighborhood.
4. **TIF and exempt parcels are left out.**
5. **The 4:1 ratio is illustrative.** The bill sets no ratio.

## Open issue: the inputs are from different years

- The county's `TaxCapacity` field is for the 2026 assessment (taxes payable 2027).
- Today's tax (`TotalTax1`) is for taxes payable 2026.
- The land share (`EMVLand1`, `EMVBuilding1`) is from the 2025 assessment.

So part of each parcel's modeled change is one year of assessment change, not the land value tax.

A check: run the tax capacity model with no land shift at all (a 1:1 ratio). Bills should not move, but
they do. The median home moves −1.4%; one home in ten falls more than 8.9% and one in ten rises more
than 5.9%. Totals for the six largest categories move between −3.9% and +4.5%. Two things cause this:
the year mismatch, and treating the whole bill as one pot (judgment call 2). We have not separated them.

The market value run in Step 6b does not have the year mismatch: its values and its tax are from the
same year.

Not fixed. Options are to use the 2026 land share with `TaxCapacity`, or to wait for payable-2027 tax
amounts.
