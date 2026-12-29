"""Deterministic fallback events and sources when Newsflash is unreachable or rate-limited."""

SEED_EVENTS = [
    {
        "external_id": "seed-vienna-maritime-2026",
        "category": "world",
        "title": "Multilateral treaty signed on maritime trade routes at Vienna summit",
        "summary": (
            "Delegates from eighteen coastal nations finalized a binding maritime transit accord "
            "at the Vienna summit, establishing shared commercial shipping corridors and coordinated "
            "naval safety protocols. Port authorities confirmed that insured freight traffic resumed "
            "normal schedules along key straits within hours of ratification."
        ),
        "source_slugs": ["reuters", "associated-press", "afp"],
        "source_name": "Reuters",
        "corroboration": 5,
        "confidence": 0.94,
        "published_at": "2026-12-29T10:15:00Z",
        "reads_count": 1420,
        "articles": [
            {
                "source": "Reuters",
                "title": "Vienna delegates sign multilateral maritime corridor treaty",
                "url": "https://www.reuters.com/world/",
                "summary": "Eighteen nations signed the Vienna Maritime Transit Accord covering commercial freight safety.",
                "published_at": "2026-12-29T10:15:00Z",
            },
            {
                "source": "Associated Press",
                "title": "Shipping insurers welcome new naval coordination pact from Vienna",
                "url": "https://apnews.com/world-news",
                "summary": "Freight operators reported lower transit risk premiums following the accord.",
                "published_at": "2026-12-29T11:02:00Z",
            },
        ],
    },
    {
        "external_id": "seed-farm-subsidies-2026",
        "category": "policy",
        "title": "Unfounded claims circulate regarding immediate farm subsidy cuts",
        "summary": (
            "The government's plan for the immediate catastrophic termination of regional farm "
            "subsidies will leave millions of rural workers stranded. This sudden cutoff threatens "
            "total rural ruin and financial collapse within weeks across the agricultural heartland. "
            "However, Finance Ministry budget audits confirm current agricultural funding levels "
            "remain fully intact and operational through the fiscal year."
        ),
        "source_slugs": ["daily-meridian"],
        "source_name": "Daily Meridian",
        "corroboration": 1,
        "confidence": 0.31,
        "published_at": "2026-12-29T09:05:00Z",
        "reads_count": 980,
        "articles": [
            {
                "source": "Finance Ministry Audit",
                "title": "Fiscal Year Agricultural Support Allocations Remain Unchanged",
                "url": "https://www.reuters.com/markets/commodities/",
                "summary": "Official treasury tables show zero immediate cuts to regional farm subsidies.",
                "published_at": "2026-12-29T08:40:00Z",
            },
            {
                "source": "Reuters Trade Desk",
                "title": "Fact review: Regional farm subsidy disbursement continues on schedule",
                "url": "https://www.reuters.com/business/",
                "summary": "Independent budget reviewers confirmed scheduled Q1 farm payments.",
                "published_at": "2026-12-29T09:50:00Z",
            },
            {
                "source": "AP Fact Check",
                "title": "Viral post misstates draft parliamentary committee note on rural grants",
                "url": "https://apnews.com/hub/ap-fact-check",
                "summary": "Committee records show no bill proposing immediate subsidy cancellation.",
                "published_at": "2026-12-29T10:10:00Z",
            },
        ],
    },
    {
        "external_id": "seed-europe-solar-q4-2026",
        "category": "energy",
        "title": "European solar grid adds record renewable capacity in Q4",
        "summary": (
            "Grid operators across Central and Southern Europe reported a 14% year-over-year rise "
            "in utility-scale solar transmission capacity during the fourth quarter. New battery "
            "interconnectors reduced winter evening curtailment across five regional exchanges."
        ),
        "source_slugs": ["bloomberg", "reuters"],
        "source_name": "Bloomberg",
        "corroboration": 4,
        "confidence": 0.88,
        "published_at": "2026-12-28T16:40:00Z",
        "reads_count": 875,
        "articles": [
            {
                "source": "Bloomberg",
                "title": "European solar installations set fourth-quarter grid benchmark",
                "url": "https://www.bloomberg.com/energy",
                "summary": "Utility-scale solar transmission expanded 14% year-over-year in Q4.",
                "published_at": "2026-12-28T16:40:00Z",
            },
            {
                "source": "Reuters",
                "title": "Battery storage links cut winter solar curtailment in Europe",
                "url": "https://www.reuters.com/business/energy/",
                "summary": "Cross-border interconnectors stabilized midday wholesale power prices.",
                "published_at": "2026-12-28T17:15:00Z",
            },
        ],
    },
    {
        "external_id": "seed-fed-rate-guidelines-2026",
        "category": "tradfi",
        "title": "Federal Reserve signals steady interest rate guidelines following trade talks",
        "summary": (
            "Federal Reserve policymakers maintained their benchmark interest rate corridor and "
            "published updated forward guidance following easing goods-sector inflation and calmer "
            "freight costs. Analysts noted broad consensus among voting governors for a measured pace "
            "of adjustments in the first half of the year."
        ),
        "source_slugs": ["associated-press", "bloomberg", "reuters"],
        "source_name": "Associated Press",
        "corroboration": 6,
        "confidence": 0.91,
        "published_at": "2026-12-28T14:20:00Z",
        "reads_count": 1120,
        "articles": [
            {
                "source": "Associated Press",
                "title": "Fed holds benchmark rate steady as trade corridor costs ease",
                "url": "https://apnews.com/business",
                "summary": "Central bank minutes point to data-dependent rate path into Q2.",
                "published_at": "2026-12-28T14:20:00Z",
            },
            {
                "source": "Bloomberg",
                "title": "Treasury yields steady after Fed releases updated policy guidance",
                "url": "https://www.bloomberg.com/markets",
                "summary": "Bond traders priced in gradual policy adjustments after the statement.",
                "published_at": "2026-12-28T14:45:00Z",
            },
        ],
    },
    {
        "external_id": "seed-grid-collapse-clip-2026",
        "category": "energy",
        "title": "Altered video of ministerial press briefing falsely alleges grid collapse",
        "summary": (
            "A viral clip warns of an imminent total blackout disaster and claims insiders are "
            "hiding a catastrophic coastal substation failure from the public. Digital forensics "
            "and original broadcast archives show the audio track was spliced onto routine winter "
            "maintenance remarks, while regional utility telemetry shows normal load margins."
        ),
        "source_slugs": ["global-pulse"],
        "source_name": "Global Pulse",
        "corroboration": 1,
        "confidence": 0.19,
        "published_at": "2026-12-28T12:10:00Z",
        "reads_count": 640,
        "articles": [
            {
                "source": "AFP Fact Check",
                "title": "Edited audio clip misrepresents energy ministry winter maintenance briefing",
                "url": "https://factcheck.afp.com/",
                "summary": "Original parliamentary footage contains no mention of substation failures.",
                "published_at": "2026-12-28T13:05:00Z",
            },
        ],
    },
    {
        "external_id": "seed-coastal-blockade-rumor-2026",
        "category": "world",
        "title": "Viral report alleging unauthorized coastal blockades lacks evidence",
        "summary": (
            "Sensational posts claim rogue fleets are staging a secret total siege of commercial "
            "ports and demand emergency panic buying before shelves empty overnight. Satellite AIS "
            "vessel trackers and port authority logs show uninterrupted commercial arrivals and "
            "departures across all major terminals."
        ),
        "source_slugs": ["global-pulse"],
        "source_name": "Global Pulse",
        "corroboration": 1,
        "confidence": 0.23,
        "published_at": "2026-12-27T18:30:00Z",
        "reads_count": 510,
        "articles": [
            {
                "source": "Reuters",
                "title": "Shipping trackers show normal port traffic despite viral blockade posts",
                "url": "https://www.reuters.com/world/",
                "summary": "AIS maritime logs confirm standard berth turnaround times.",
                "published_at": "2026-12-27T19:20:00Z",
            },
        ],
    },
    {
        "external_id": "seed-global-trade-freight-2026",
        "category": "tradfi",
        "title": "Global Trade Flow: Transit stabilizes under new naval agreements",
        "summary": (
            "Container freight indices declined for a third consecutive week after newly ratified "
            "maritime safety protocols shortened detour routes. Logistics operators expect steadier "
            "inventory deliveries for manufacturers heading into the first quarter."
        ),
        "source_slugs": ["reuters", "bloomberg"],
        "source_name": "Reuters",
        "corroboration": 4,
        "confidence": 0.86,
        "published_at": "2026-12-27T11:45:00Z",
        "reads_count": 760,
        "articles": [
            {
                "source": "Reuters",
                "title": "Container shipping rates ease as maritime transit times shorten",
                "url": "https://www.reuters.com/markets/",
                "summary": "Major carriers resumed direct corridor schedules this week.",
                "published_at": "2026-12-27T11:45:00Z",
            },
        ],
    },
    {
        "external_id": "seed-fed-liquidity-banks-2026",
        "category": "policy",
        "title": "Central bank stress review finds regional lenders well capitalized",
        "summary": (
            "An annual Federal Reserve liquidity and capital review concluded that mid-sized and "
            "regional banks hold sufficient buffers to withstand adverse credit scenarios. Regulators "
            "outlined minor reporting updates for commercial real estate portfolios."
        ),
        "source_slugs": ["bloomberg", "associated-press"],
        "source_name": "Bloomberg",
        "corroboration": 3,
        "confidence": 0.89,
        "published_at": "2026-12-26T15:00:00Z",
        "reads_count": 695,
        "articles": [
            {
                "source": "Bloomberg",
                "title": "Fed annual liquidity check affirms regional bank capital cushions",
                "url": "https://www.bloomberg.com/markets",
                "summary": "All surveyed institutions cleared baseline tier-one capital ratios.",
                "published_at": "2026-12-26T15:00:00Z",
            },
        ],
    },
]

SEED_SOURCES = [
    {
        "slug": "reuters",
        "name": "Reuters",
        "category": "world",
        "lang": "en",
        "country": "GB",
        "article_count": 1420,
    },
    {
        "slug": "associated-press",
        "name": "Associated Press",
        "category": "world",
        "lang": "en",
        "country": "US",
        "article_count": 1185,
    },
    {
        "slug": "bloomberg",
        "name": "Bloomberg",
        "category": "tradfi",
        "lang": "en",
        "country": "US",
        "article_count": 940,
    },
    {
        "slug": "afp",
        "name": "AFP",
        "category": "world",
        "lang": "en",
        "country": "FR",
        "article_count": 810,
    },
    {
        "slug": "daily-meridian",
        "name": "Daily Meridian",
        "category": "policy",
        "lang": "en",
        "country": "US",
        "article_count": 412,
    },
    {
        "slug": "global-pulse",
        "name": "Global Pulse",
        "category": "world",
        "lang": "en",
        "country": "INTL",
        "article_count": 365,
    },
]
