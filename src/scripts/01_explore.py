# todo sort all the warnings
import sys
from minipollo.io import load_all
from minipollo.stats import count_by_channel, clean_channels, rule_impact, sort_channels
from pathlib import Path
import random

if len(sys.argv) < 2:
    print("No message path provided")
    exit(1)
MESSAGE_PATH = Path(sys.argv[1])
# print the number of channels
channels = load_all(MESSAGE_PATH)
channels_keys = channels.keys()
print("[Number of channels]: ", len(channels_keys))
# print the number of raw messages
message_count_by_channel = count_by_channel(channels)
count_by_channel_keys = message_count_by_channel.keys()
message_count_raw = 0
for key in count_by_channel_keys:
    message_count_raw += message_count_by_channel[key]
print("[Number of raw messages]: ", message_count_raw)
# print the number of clean messages
cleaned_channels = clean_channels(channels)
count_by_cleaned_channel = count_by_channel(cleaned_channels)
count_by_cleaned_channel_keys = count_by_cleaned_channel.keys()
cleaned_message_count = 0
for key in count_by_cleaned_channel_keys:
    cleaned_message_count += count_by_cleaned_channel[key]
print("[Number of clean messages]: ", cleaned_message_count)
# print the percentage of clean messages
cleaned_message_percentage = (cleaned_message_count*100) / message_count_raw
print(f"[Percentage of cleaned messages]: {cleaned_message_percentage:.2f}%")

# print the number of messages disposed or edited by each rule
impacts = rule_impact(channels)

print("[Messages edited/deleted by Bot commands]: ", impacts["Bot commands"])
print("[Messages edited/deleted by Junk messages]: ", impacts["Junk messages"])
print("[Messages edited/deleted by Stripped links]:", impacts["Stripped links"])
print("[Messages edited/deleted by Stripped pings]: ", impacts["Stripped pings"])
print("[Messages edited/deleted by Empty messages after stripping]: ",
      impacts["Empty messages after stripping"])

# Top 20 channels by cleaned count, raw count next to it

sorted_channels = sort_channels(message_count_by_channel)
sorted_cleaned_channels = sort_channels(count_by_cleaned_channel)

print_range = 20 if len(sorted_channels) > 20 else len(sorted_channels)
for i in range(0, print_range):
    print(f"Channel {sorted_channels[i][0]} has {
          sorted_cleaned_channels[i][1]} cleaned messages and {sorted_channels[i][1]} raw messages")


# print 30 random samples from cleaned messages
messages = list()
for key in cleaned_channels:
    messages = messages + cleaned_channels[key]

sample = random.sample(messages, 30)
print(sample)
