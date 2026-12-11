import re

# removes discord user, role and channel pings, collapses left over spaces and trims the end


def strip_pings(text: str) -> str:
    return re.sub(r" +", " ", re.sub(r"<(?:@!?|#|@&)\d+>", "", text)).strip()


def find_link_end(text: str, link_start: int) -> int:
    for i in range(link_start, len(text)):
        if text[i].isspace():
            return i


def strip_links(text: str) -> str:
    http_link_location = text.find("http://")
    https_link_location = text.find("https://")
    while http_link_location != -1 or https_link_location != -1:
        if http_link_location != -1:
            http_link = text[http_link_location:
                             find_link_end(text, http_link_location)]
            text = text.replace(http_link, "(LINK)")
        if https_link_location != -1:
            https_link = text[https_link_location:
                              find_link_end(text, https_link_location)]
            text = text.replace(https_link, "(LINK)")
        http_link_location = text.find("http://")
        https_link_location = text.find("https://")
    return text


def is_bot_command(text: str) -> bool:
    prefixes = ["!", "/", "."]
    for prefix in prefixes:
        if text.find(prefix) == 0:
            return True
    return False


# junk is if the length is over max_length, is only numeric or if it contains a long unbroken string(could be a token or something)
def is_junk(text: str) -> bool:
    max_length = 500
    if len(text) > max_length:
        return True
    if text.isnumeric():
        return True
    words = text.split(" ")
    for word in words:
        if len(word) > 20:
            return True
    return False


def clean_message(text: str) -> str | None:
    if is_bot_command(text):
        return None
    text = strip_pings(text)
    text = strip_links(text)
    if is_junk(text):
        return None
    if len(text) == 0:
        return None
    return text
