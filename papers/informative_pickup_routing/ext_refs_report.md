# External reference verification

Source for all entries: Crossref REST API (https://api.crossref.org/works?query.bibliographic=...), i.e. the DOI registry
metadata supplied by the publishers; the DOI is shown in each entry. Publisher pages were not separately fetched.
Existing keys in references.bib were checked; none of the keys below duplicate an entry (secomandi2000 is repeated here for confirmation only; its existing entry is in submission_orsp/references.bib).

| # | Reference | Status | DOI / source | Correction |
|---|---|---|---|---|
| 1 | Secomandi 2001, Oper. Res. 49(5) | confirmed | 10.1287/opre.49.5.796.10608, pp. 796-802 | none |
| 2 | Secomandi 2000, C&OR 27(11-12) | confirmed | 10.1016/S0305-0548(99)00146-X, pp. 1201-1225 | issue is 11-12 |
| 3 | Novoa & Storer 2009, EJOR 196(2) | confirmed | 10.1016/j.ejor.2008.03.023, pp. 509-515 | none |
| 4 | Goodson, Ohlmann, Thomas, cyclic-order neighborhoods | corrected | 10.1016/j.ejor.2011.09.023 | EJOR 217(2):312-323, year **2012** not 2013 |
| 5 | Goodson, Thomas, Ohlmann 2016, Transp. Sci. 50(2) | confirmed | 10.1287/trsc.2015.0591, pp. 591-607 | none |
| 6 | Goodson, Thomas, Ohlmann 2017, EJOR 258(1) | confirmed | 10.1016/j.ejor.2016.09.040, pp. 216-229 | none |
| 7 | Bertsimas 1992, Oper. Res. 40(3) | confirmed | 10.1287/opre.40.3.574, pp. 574-585 | none |
| 8 | Powell & Ryzhov 2012, Optimal Learning, Wiley | confirmed | 10.1002/9781118309858 (ISBN 9780470596692) | none |
| 9 | Frazier, Powell, Dayanik 2008, SICON 47(5) | confirmed | 10.1137/070693424, pp. 2410-2439 | none |
| 10 | Gupta, Nagarajan, Singla stochastic probing | corrected | SODA 2016 10.1137/1.9781611974331.ch120 (pp. 1731-1747, "Algorithms and adaptivity gaps for stochastic probing"); SODA 2017 10.1137/1.9781611974782.111 (pp. 1688-1702, "Adaptivity gaps for stochastic probing: submodular and XOS functions") | Two distinct SODA papers (2016, 2017). **No journal version found in Crossref.** Do not cite as MOR. |
| 11 | Gupta, Krishnaswamy, Nagarajan, Ravi, Running errands in time | confirmed | MOR 40(1):56-79, 2015, 10.1287/moor.2014.0656 | none (SODA 2012 conference version also exists: 10.1137/1.9781611973099.121, not included) |
| 12 | Other Goodson papers | confirmed (extra) | goodson2013: Oper. Res. 61(1):138-154, 10.1287/opre.1120.1127 (multivehicle, duration limits); goodson2012cyclic (item 4). Ulmer, Goodson, Mattfeld, Thomas 2020 (EURO J. Transp. Logist. 9(2):100008, 10.1016/j.ejtl.2020.100008, "On modeling stochastic dynamic vehicle routing problems") exists; not added since ulmer2020 is already in the bib (key assumed to be that paper). | I did not find a separate "preemptive restocking" paper to confirm; not included. |
| 13 | Crowdsourced / reassignment | confirmed (one) | Dayarian & Savelsbergh 2020, POM 29(9):2153-2174, 10.1111/poms.13219 | only one added |
| 14 | Information collection in routing | one found | Ryzhov & Powell 2011, "Information collection on a graph", Oper. Res. 59(1):188-201, 10.1287/opre.1100.0873 (knowledge-gradient on shortest-path/graph problems) | A second verified paper on learning within vehicle routing proper was not found; not invented. |

Not confirmed / left out: journal version of the Gupta-Nagarajan-Singla probing papers; preemptive-restocking paper; second learning-in-routing paper.
Note: the existing bib's ulmer2019adp / ulmer2020 should correspond to Ulmer, Goodson, Mattfeld, Hennig, Transp. Sci. 53(1):185-202 (10.1287/trsc.2017.0767) and the EJTL paper above.
