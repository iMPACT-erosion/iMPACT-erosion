"""Illustrated annual sediment budget for the introductory Streamlit experiment."""
from __future__ import annotations


def sediment_budget(retention: int) -> tuple[int, int, int]:
    """Start 11 balanced slope, with channel retention varied in 5% steps."""
    if not 0 <= retention <= 100 or retention % 5:
        raise ValueError("Choose channel retention from 0 to 100 in steps of five.")
    stored = 60 * retention // 100
    return 40, stored, 60 - stored


def valley_svg(retention: int) -> str:
    """Draw the orchard and an exactly proportional strip for the three destinations."""
    land, bed, outlet = sediment_budget(retention)
    trees = []
    for row, (x, y, size, count) in enumerate([
        (12, 118, .46, 9), (0, 141, .64, 7), (22, 177, .86, 5),
        (0, 216, 1.18, 4), (34, 261, 1.48, 2),
    ]):
        for j in range(count):
            px = x + j * 69 * size
            py = y + px * (.18 + .025 * row) + j * j * .39
            trees.append(f'<use href="#olive" transform="translate({px} {py}) scale({size})"/>')
    # 6 SVG units represent one tonne. Labels stay readable even for a zero share.
    segments = []
    left = 20
    labels = [(land, 'On the slope', '#9c491e'), (bed, 'In the streambed', '#805b0d'),
              (outlet, 'Past the outlet', '#146086')]
    for j, (tonnes, label, colour) in enumerate(labels):
        x = 120 + 200 * j
        segments.append(f"""
        <rect x="{left}" y="322" width="{6*tonnes}" height="12" fill="{colour}"/>
        <text x="{x}" y="375" fill="{colour}" font-size="35" font-weight="700">{tonnes} t</text>
        <text x="{x}" y="405" fill="#243f42" font-size="21">{label}</text>""")
        left += 6 * tonnes
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 430" width="640" height="430">
    <title>Of 100 tonnes, {land} settle on the slope, {bed} in the streambed and {outlet} leave the valley.</title>
    <defs>
      <linearGradient id="sky" x2="0" y2="1"><stop stop-color="#bfe1df"/><stop offset="1" stop-color="#fff3cf"/></linearGradient>
      <linearGradient id="soil" x2=".3" y2="1"><stop stop-color="#ffce80"/><stop offset="1" stop-color="#b75b31"/></linearGradient>
      <clipPath id="frame"><rect width="640" height="430" rx="24"/></clipPath>
      <clipPath id="picture"><rect width="640" height="302"/></clipPath>
      <g id="olive">
        <ellipse cx="9" cy="0" rx="22" ry="4" fill="#76442c" opacity=".34"/>
        <path d="M-3 0L-1 -11L-8 -21L0 -16L8 -24L3 -11L4 0Z" fill="#603f2c"/>
        <path d="M-16 -16Q-27 -25 -15 -33Q-14 -43 -3 -42Q6 -50 14 -37Q28 -34 21 -20Q16 -13 5 -16Q-4 -9 -16 -16" fill="#215449"/>
        <path d="M-21 -26Q-20 -36 -13 -36Q-9 -47 1 -42Q9 -44 14 -34Q10 -26 1 -30Q-6 -21 -13 -25Z" fill="#688849"/>
        <path d="M-13 -36Q-7 -47 4 -41L-4 -36Z" fill="#a3ae57"/>
      </g>
    </defs>
    <g clip-path="url(#frame)">
    <rect width="640" height="430" fill="#f3f5ec"/>
    <g clip-path="url(#picture)">
    <rect width="640" height="170" fill="url(#sky)"/>
    <circle cx="470" cy="67" r="41" fill="#fff5c3"/>
    <path d="M0 94L91 61L159 83L222 43L250 48L285 33L353 78L403 64L492 108L571 59L640 42V190H0Z" fill="#92b9ac"/>
    <path d="M0 114L118 70L222 112L281 81L348 97L396 122L522 83L553 90L640 58V185H0Z" fill="#598e7e"/>
    <path d="M0 123Q135 68 350 136Q490 126 640 91V310H0Z" fill="#a2b968"/>
    <path d="M320 168Q495 138 640 100V222L460 257Z" fill="#d9c06a"/>
    <path d="M386 164Q538 141 640 105M390 173Q510 164 640 121M430 184Q562 163 640 143" stroke="#f6dc88" stroke-width="5" fill="none"/>
    <g fill="#f9f1d4"><path d="M459 120V100H501V120Z"/><path d="M489 120V108H521V120Z"/></g>
    <path d="M454 101L464 92H494L506 101ZM484 109L495 103H514L525 109Z" fill="#b55831"/>
    <path d="M468 111V120H475V111ZM482 105V110H488V105ZM505 113V120H510V113Z" fill="#375952"/>
    <path d="M443 123Q429 116 443 76Q455 116 443 123M532 119Q521 113 533 84Q543 114 532 119" fill="#275b45"/>
    <path d="M0 127Q270 147 396 195Q504 238 640 165V310H0Z" fill="#72934f"/>
    <path d="M0 95C159 110 247 160 299 195S409 255 526 310H0Z" fill="url(#soil)"/>
    <path d="M0 130Q180 152 283 203M0 155Q171 178 261 219M0 190Q147 213 244 255M0 230L231 302" stroke="#eca558" stroke-width="10" fill="none"/>
    {''.join(trees)}
    <path d="M370 136C258 164 527 155 407 199C302 229 296 218 475 310H640V233C528 231 501 201 468 191C492 148 311 164 370 136" fill="#396e4a"/>
    <path d="M370 136C270 163 537 159 407 199C306 231 307 216 469 310H615C556 242 365 250 441 202C536 150 291 165 370 136" fill="#efd599"/>
    <path d="M370 136C270 163 541 161 410 200C324 226 321 222 486 310H588C495 243 350 242 434 201C537 151 291 165 370 136" fill="#52b1bc"/>
    <path d="M371 136C288 163 518 160 417 201C335 231 353 222 517 310" stroke="#ceede1" fill="none" stroke-width="3"/>
    <path d="M640 178Q526 170 454 217Q579 252 640 310Z" fill="#1e5949"/>
    <use href="#olive" transform="translate(572 212) scale(1.05)"/>
    <use href="#olive" transform="translate(627 259) scale(1.68)"/>
    <path d="M83 47q6 -4 13 3q5 -8 13 -7M127 31q4 -3 9 2q6 -6 11 -4" stroke="#3b6669" stroke-width="2.4" fill="none"/>
    </g>
    <g font-family="Arial,sans-serif" text-anchor="middle">{''.join(segments)}</g>
    </g></svg>"""
