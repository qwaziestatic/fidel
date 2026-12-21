"""What the bot says. Amharic first; /start and /help end with one English line."""

from __future__ import annotations

# The privacy line on /start: questions and votes are stored without names or ids.
PRIVACY = "ጥያቄዎችና ድምፆች ያለ ስም ወይም መለያ ቁጥር ይቀመጣሉ።"

START = (
    "ሰላም! እኔ ፊደል ነኝ። ጥያቄዎን በአማርኛ ይጻፉልኝ፤ ከአማርኛ ውክፔዲያ ምንጮችን ጠቅሼ እመልሳለሁ።\n"
    f"{PRIVACY}\n"
    "Ask me anything in Amharic; answers come from Amharic Wikipedia, with sources."
)

HELP = (
    "ማንኛውንም ጥያቄ በአማርኛ ይጻፉ፤ ለምሳሌ፦ ዓባይ ወንዝ የት ይጀምራል?\n"
    "መልሱ ከውክፔዲያ በተገኙ ምንጮች ላይ ብቻ የተመሠረተ ነው፤ [1]፣ [2] ... ከመልሱ በታች ያሉትን "
    "ምንጮች ያመለክታሉ።\n"
    "መልሱ ከጠቀመዎት 👍፣ ካልጠቀመዎት 👎 ይጫኑ።\n"
    "Type a question in Amharic. Numbers like [1] point to the sources under the answer."
)

SOURCES = "ምንጮች፦"
SEARCHED = "የተፈለጉ ምንጮች፦"
# Same wording as the API's notice (fidel.api.app.UNAVAILABLE), used if the API sends none.
UNAVAILABLE = "መልሱ አሁን ሊገኝ አልቻለም። ከታች የተፈለጉትን ምንጮች ማንበብ ይችላሉ፤ እባክዎ ቆይተው እንደገና ይሞክሩ።"
API_DOWN = "ይቅርታ፣ አገልግሎቱ አሁን አይሠራም። እባክዎ ቆይተው እንደገና ይሞክሩ።"
RATE_LIMITED = "ይቅርታ፣ በአጭር ጊዜ ውስጥ ብዙ ጥያቄዎችን ልከዋል። እባክዎ ከ{wait} በኋላ እንደገና ይሞክሩ። 🙏"
NOT_TEXT = "እባክዎ ጥያቄዎን በጽሑፍ ይላኩ።"
VOTE_THANKS = "ስለ አስተያየትዎ እናመሰግናለን!"
VOTE_FAILED = "ይቅርታ፣ ድምፅዎን ማስቀመጥ አልተቻለም።"


def wait_text(seconds: float) -> str:
    """'40 ሰከንድ' under a minute, else whole minutes rounded up: '3 ደቂቃ'."""
    seconds = max(1, int(seconds + 0.999))
    if seconds < 60:
        return f"{seconds} ሰከንድ"
    return f"{(seconds + 59) // 60} ደቂቃ"
