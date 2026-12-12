"""Where does FineTranslations' text come from, and is the Wikipedia half big enough to train?

FineTranslations is FineWeb2 (CommonCrawl) text machine-translated into English by Gemma3-27B,
so document_url is the page its *non-English* side was crawled from. Restricting to the
language's own Wikipedia gives a same-source comparison against our mined corpus, but only if
enough records survive -- the paper's floor is 900 pairs. Counted with wiki_article_url, the
same predicate the arms use, so these numbers are what the arms will actually contain.
"""
import collections
import sys
import urllib.parse

sys.path.insert(0, "scripts")
import data_value_experiment as dve

table = dve.hub_parquet(dve.PUBLIC, "data/baseline.parquet")
columns = table.to_pydict()

hosts = collections.defaultdict(collections.Counter)
own_wiki = collections.Counter()
any_wiki = collections.Counter()
total = collections.Counter()
no_url = collections.Counter()

for index in range(table.num_rows):
    if columns["corpus"][index] != "FineTranslations":
        continue
    language = columns["tl"][index]
    total[language] += 1
    url = columns["document_url"][index]
    if not url:
        no_url[language] += 1
        continue
    hosts[language][urllib.parse.urlparse(url).netloc.lower().removeprefix("www.")] += 1
    if dve.wiki_article_url(url, language):
        own_wiki[language] += 1
    if dve.wiki_article_url(url):
        any_wiki[language] += 1

print(f"{'lang':5} {'rows':>8} {'own-wiki articles':>18} {'share':>7} "
      f"{'any wiki':>9} {'no url':>7}  top hosts")
for language in sorted(total, key=lambda k: -total[k]):
    top = ", ".join(f"{h} {n:,}" for h, n in hosts[language].most_common(3))
    print(f"{language:5} {total[language]:8,} {own_wiki[language]:18,} "
          f"{own_wiki[language] / total[language]:6.2%} {any_wiki[language]:9,} "
          f"{no_url[language]:7,}  {top}")

print()
print("floor is 900 pairs before contamination filtering and dedup; "
      "arms below it are not run")
for language in ("als", "bar", "glk"):
    if language in total:
        verdict = "runnable" if own_wiki[language] >= 900 else "BELOW FLOOR"
        print(f"  {language}: wiki half {own_wiki[language]:,}, "
              f"non-wiki half {total[language] - own_wiki[language]:,}  -> {verdict}")
