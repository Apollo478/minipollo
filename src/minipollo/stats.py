from minipollo.clean import clean_message, is_bot_command, is_junk, strip_links, strip_pings


def count_by_channel(channels: dict[str, list[dict]]) -> dict[str, int]:
    result = dict()
    channel_keys = channels.keys()
    for key in channel_keys:
        message_count = len(channels[key])
        result[key] = message_count
    return result


def clean_channels(channels: dict[str, list[dict]]) -> dict[str, list[dict]]:
    result = dict()
    channel_keys = channels.keys()

    for key in channel_keys:
        messages = channels[key]
        cleaned_messages = []
        for message in messages:
            msg = message["Contents"]
            cleaned_message_content = clean_message(msg)
            if cleaned_message_content is not None:
                cleaned_message = message.copy()
                cleaned_message["Contents"] = cleaned_message_content
                cleaned_messages.append(cleaned_message)
        result[key] = cleaned_messages
    return result


def sort_channels(channels: dict[str, int]) -> list[tuple[str, int]]:
    result = list()
    channel_keys = channels.keys()
    for key in channel_keys:
        result.append((key, channels[key]))
    result.sort(key=lambda channel: channel[1], reverse=True)
    return result


def rule_impact(channels: dict[str, list[dict]]) -> dict[str, int]:
    is_bot_count = 0
    is_junk_count = 0
    pings_stripped_count = 0
    links_stripped_count = 0
    empty_after_strip_count = 0
    channel_keys = channels.keys()
    for key in channel_keys:
        messages = channels[key]
        for message in messages:
            newMessage = message["Contents"]
            if is_bot_command(newMessage):
                is_bot_count += 1
            if is_junk(newMessage):
                is_junk_count += 1
            if strip_links(newMessage) != newMessage:
                links_stripped_count += 1
                newMessage = strip_links(newMessage)
            if strip_pings(newMessage) != newMessage:
                pings_stripped_count += 1
                newMessage = strip_pings(newMessage)
            if len(newMessage) == 0:
                empty_after_strip_count += 1
    result = dict()
    result["Bot commands"] = is_bot_count
    result["Junk messages"] = is_junk_count
    result["Stripped links"] = links_stripped_count
    result["Stripped pings"] = pings_stripped_count
    result["Empty messages after stripping"] = empty_after_strip_count
    return result
