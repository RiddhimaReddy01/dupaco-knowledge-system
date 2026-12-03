def url_authority(url: str) -> int:
    u = url.lower()

    if "info.dupaco.com" in u:
        return -100

    score = 0

    RATE_PATHS = [
        "/personal/savings", "/personal/loans", "/personal/credit-card",
        "/personal/credit-cards", "/business/savings", "/business/loans",
        "/business/credit-card", "/business/credit-cards",
        "savings-account", "auto-motorcycle-loans", "home-loans",
        "#rates", "/rates", "switch-and-earn", "cash-management",
        "checking-accounts", "personal-loans",
    ]
    if any(p in u for p in RATE_PATHS):
        score += 10

    PRODUCT_PATHS = ["/personal/", "/business/", "/members/"]
    if any(p in u for p in PRODUCT_PATHS):
        score += 5

    STALE_PATHS = [
        "/blog", "/news", "/newsroom", "/press-release",
        "/hubfs/", ".pdf",
        "/calculator", "/tools",
        "/about", "/careers", "/community",
        "/learn", "/scholarship", "/youth",
    ]
    if any(p in u for p in STALE_PATHS):
        score -= 10

    path = u.split("?")[0].split("#")[0]
    depth = len([s for s in path.split("/") if s])
    score -= max(0, depth - 4)

    return score
