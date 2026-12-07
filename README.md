# Efficient Crawling for Scalable Web Data Acquisition 

This repository provides the code, data, and supplementary material of our work on focused crawling for Web data acquisition, first published in the conference paper *Efficient Crawling for Scalable Web Data Acquisition* (EDBT 2026). The code also implements extensions studied in an extended version of this work, currently under review: [multi-hop rewards](#multi-hop-rewards), [JavaScript-rendered replication](#javascript-rendered-replication), [bounds on the offline optimum](#offline-optimum), and [new analyses](#analyses).

## Extended version of the conference paper

[The extended version of the conference paper](extended_version.pdf) presents the following additional material in its Appendix (numbering as in the conference paper):
- The proof of Proposition 4
- Additional details about the websites’ characteristics
- The MIME type list defining the targets used in the experiments
- The initial keyword set provided to TRES
- A complete blocklist of URL extensions and MIME types
- The plots of the 8 websites that could not be included in Figure 4
- The exhaustive plots from the hyper-parameter studies
- Extra examples of typical tag paths
- Plots and inter-site confusion matrices for URL classifier models evaluation (exhaustive 88 confusion matrices can be found under [url_classifier_confusion_matrices](url_classifier_confusion_matrices/))
- Additional results on URL classification quality
- A visualization of the early-stopping mechanism for two websites
- A table summarizing the main characteristics of related focused crawlers
- An extended discussion of other crawler types, as well as alternatives to AUER for MAB algorithms

## Websites

Since intellectual property laws forbids us to redistribute content we are not author of, we cannot provide direct access to the replicated websites used in the paper to conduct experiments. These datasets can be provided upon request, however. The original websites are available from the following URLs:

- <https://www.abs.gov.au/>
- <https://www.assemblee-nationale.fr/>
- <https://www.bea.gov/>
- <https://www.census.gov/>
- <https://www.collectivites-locales.gouv.fr/>
- <https://www.cnis.fr/>
- <https://www.education.gouv.fr/>
- <https://www.ilo.org/>
- <https://www.interieur.gouv.fr/>
- <https://www.insee.fr/>
- <https://www.soumu.go.jp/>
- <https://www.justice.gouv.fr/>
- <https://nces.ed.gov/>
- <https://www.oecd.org/>
- <https://okfn.org/>
- <https://www.psa.gov.qa/>
- <https://www.who.int/>
- <https://www.worldbank.org/>

## Code

The source code of two types of crawlers are made available under the [MIT License](LICENSE).

### Local Crawlers

You will find in the [local_crawlers](code/local_crawlers/) folder, the code we used to conduct crawling experiments locally. Specifically:

* [data](code/local_crawlers/data/) is the place where locally replicated websites in the form of a `.db` file should be found.
* [crawlers](code/local_crawlers/crawlers/) contains the code of the different crawlers we present in the paper: our approach as well as baselines (one subdirectory for each crawler). [generic_local_crawler.py](code/local_crawlers/crawlers/generic_local_crawler.py) contains the local crawling framework used for all different crawlers, and [rl_actions.py](code/local_crawlers/crawlers/rl_actions.py) manages the actions when reinforcement learning is used.
* [crawl.sh](code/local_crawlers/crawl.sh) is a script that runs crawls by choosing a crawler, its parameters, etc.
* [graphical_results](code/local_crawlers/graphical_results/) contains the code used to generate plots from crawls runs, exactly as in the paper.
* [generate_plot.sh](code/local_crawlers/generate_plot.sh) is a script that generates plots by specifying where are the crawl results, which crawlers you want to integrate, etc.

### On-Line to Local Crawler

In [online_to_local_crawler](code/online_to_local_crawler), you will find a script [online_to_local_crawling.sh](code/online_to_local_crawler/online_to_local_crawling.sh) that can be used to make local replications of websites, to further conduct local crawling experiments, as presented above. The replications as stored are SQLite3 [^1] relational databases in the [data](code/local_crawlers/data/) folder. 

### Semi-Online Crawlers

In [semi_online_crawlers](code/semi_online_crawlers) you will find the code we used to conduct the "semi-online" experiments, i.e., first checking if the wanted resource is on a local database, and otherwise crawling and storing it locally. Specifically:
* [data](code/semi_online_crawlers/data/) is the place where are stored the local databases as `.db` files (in which we look for and add resources during the crawls)
* [crawlers](code/semi_online_crawlers/crawlers/) contains the code of our crawler and the different baselines, leveraging the Scrapy [^2] framework. 
* [crawl.sh](code/semi_online_crawlers/crawl.sh) is a script that runs crawls by choosing a crawler and specifying its parameters.
* [graphical_results](code/semi_online_crawlers/graphical_results/) contains the code used to generate plots from crawls runs, exactly as in the paper.
* [generate_plot.sh](code/semi_online_crawlers/generate_plot.sh) is a script that generates plots by specifying where are the crawl results, which crawlers you want to integrate, etc.

### Multi-Hop Rewards

The Sleeping-Bandit crawler of [auer.py](code/local_crawlers/crawlers/auer/auer.py) also implements the multi-hop rewards of the journal version of the article, which credit pages leading to targets several hops away, without any additional request. [crawl.sh](code/local_crawlers/crawl.sh) asks for three additional parameters (press Enter to keep the default):
* the reward: `immediate` (default, the crawler of the conference version), `deferred` (SB-DEFERRED: the action that led to a page is credited when the pages discovered on it are crawled) or `bootstrapped` (SB-BOOTSTRAPPED: the action that led to a page is credited at once with the current estimate of the actions discovered on it);
* the discount factor gamma (default 0.5);
* the horizon H of deferred rewards, in hops (default 2): when a crawled page links r > 0 new targets, the action that led to its ancestor j hops up is credited with gamma^j r, for 1 <= j < H.

The same parameters can be given directly to `crawlers/auer/auer.py`, after its ten usual arguments. With a multi-hop reward, each run also writes `page_rewards.csv` (crawling step, action, and immediate reward of each crawled HTML page other than the starting one), used by [action_homogeneity.py](code/analyses/action_homogeneity.py).

### JavaScript-Rendered Replication

[rendered_replication](code/rendered_replication) replicates a website as [online_to_local_crawler](code/online_to_local_crawler) does, but renders each HTML page with a headless Chromium browser (Playwright 1.49) and stores the rendered DOM instead of the raw HTML, which is kept in a separate table. The local crawlers then run unchanged on the replica:
* [run_rendered_replication.sh](code/rendered_replication/run_rendered_replication.sh) runs [rendered_replication.py](code/rendered_replication/rendered_replication.py) in the official Playwright Docker image (`robots.txt` is obeyed, with a delay of at least one second between two requests); `rendered_replication.py --resume` continues an interrupted replica from its database;
* [fetch_linked_files.py](code/rendered_replication/fetch_linked_files.py) adds to a copy of the replica the files linked from its pages and not yet retrieved;
* [prepare_replica.py](code/rendered_replication/prepare_replica.py) writes the database read by the local crawlers, to be placed in [data](code/local_crawlers/data/), with a row for the website in `data/site_names_to_urls.db`.

### Offline Optimum

[optimum_bounds.py](code/offline_optimum/optimum_bounds.py) bounds, on a replicated website, the minimal number of requests needed to retrieve 25, 50, 90 and 100% of its reachable targets with full knowledge of the website. The lower bound counts the targets, the root, and the smallest number of pages that would link enough targets if no two of them linked the same target (the pages linking the most targets are taken first), ignoring how to reach them; the upper bound is a feasible crawl, built greedily on the shortest-path tree from the root. It also writes both bounds as curves of (HTML pages, targets) points, the number of requests being their sum, as plotted in the article.

### Analyses

[analyses](code/analyses) contains the scripts of the main new analyses of the journal version:
* [multihop_comparison.py](code/analyses/multihop_comparison.py) compares crawl experiments with multi-hop rewards to an experiment with the immediate reward, on each website: median ratios of the requests needed to retrieve 50 and 90% of the targets, and of the non-target volume needed to reach 50 and 90% of the target volume, with two-sided Mann-Whitney tests and a Benjamini-Hochberg correction (the curve files read in each run directory can be set with `--targets-curve` and `--volume-curve`);
* [action_homogeneity.py](code/analyses/action_homogeneity.py) measures how homogeneous the actions built by the crawler are, compared with actions of the same sizes filled at random;
* [tag_path_names.py](code/analyses/tag_path_names.py) measures, on a replica, the share of links whose tag path contains generated class or identifier names (CSS-in-JS tools, content management systems) or volatile ones (found on at most 5 pages);
* [dataset_annotations.py](code/analyses/dataset_annotations.py) detects schema.org `Dataset` annotations (JSON-LD, microdata, RDFa) on a replica, and the targets they announce that no link gives.

Each script prints its usage when run without arguments (`-h` for those with options).

[^1]: https://docs.python.org/3/library/sqlite3.html
[^2]: https://pypi.org/project/Scrapy/
