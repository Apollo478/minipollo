from minipollo.clean import strip_pings, strip_links, is_bot_command, is_junk, clean_message


def test_ping_user():
    assert strip_pings(
        "<@2123123123> that movie was bad") == "that movie was bad"


def test_ping_channel():
    assert strip_pings(
        "what youre looking for is this channel <#2123123123>") == "what youre looking for is this channel"


def test_ping_role():
    assert strip_pings(
        "this the role <@&2123123123>") == "this the role"


def test_ping_unique():
    assert strip_pings(
        "<@2123123123>") == ""


def test_link_http():
    assert strip_links(
        "http://fdgdfgdg this is the link") == "(LINK) this is the link"


def test_link_https():
    assert strip_links(
        "this is the link https://fdgdfgdg") == "this is the link (LINK)"


def test_links():
    assert strip_links(
        "these are the links https://fdgdfgdg https://fdgdfgdg") == "these are the links (LINK) (LINK)"


def test_is_bot():
    assert is_bot_command(
        "!pollo car") == True


def test_is_not_bot():
    assert is_bot_command(
        "pollo car") == False


def test_is_junk():
    assert is_junk("jhfkqjhfkjqdhgjkdfghjghjkdfghjkfhg") == True


def test_is_not_junk():
    assert is_junk(
        "i don't think this is a junk message") == False


def test_clean_message_bot():
    assert clean_message(".pollo") == None


def test_clean_message_bot():
    assert clean_message(".pollo") == None


def test_clean_message_ping():
    assert clean_message("<@12312313>") == None


def test_clean_message_empty():
    assert clean_message("") == None


def test_clean_message_normal():
    assert clean_message("no ping test") == "no ping test"
