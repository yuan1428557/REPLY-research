import pandas as pd
import re
import random
import sys
import csv

csv.field_size_limit(sys.maxsize)

# =========================
# basic settings
# =========================
INPUT_FILE = "emails.csv"
OUTPUT_FILE = "emails_200_pairs.csv"

MIN_EMAILS_PER_PAIR = 5
NUM_PAIRS = 200
RANDOM_SEED = 42


# =========================
# Step 1: load raw data
# =========================
def load_raw_data(filepath):
    # each row is a full email as text
    df = pd.read_csv(filepath, header=None, names=["raw"], encoding="utf-8", engine="python")
    print(f"[INFO] original size: {len(df)}")
    return df


# =========================
# Step 2: extract fields
# =========================
def parse_email(text):
    try:
        # extract basic fields using regex
        from_match = re.search(r"From:\s*(.*)", text)
        to_match = re.search(r"To:\s*(.*)", text)
        date_match = re.search(r"Date:\s*(.*)", text)
        subject_match = re.search(r"Subject:\s*(.*)", text)

        from_email = from_match.group(1).strip() if from_match else None
        to_email = to_match.group(1).strip() if to_match else None
        date = date_match.group(1).strip() if date_match else None
        subject = subject_match.group(1).strip() if subject_match else ""

        return pd.Series([from_email, to_email, date, subject, text])

    except:
        return pd.Series([None, None, None, "", text])


def extract_structured_fields(df):
    # create structured columns
    df[['From', 'To', 'Date', 'Subject', 'Body']] = df['raw'].apply(parse_email)
    return df


# =========================
# filter invalid emails
# =========================
def is_valid_email(email):
    email = str(email).lower()

    # common system or useless email patterns
    bad_keywords = [
        'no-reply', 'noreply', 'system',
        'newsletter', 'list', 'daemon',
        'mailman', 'admin', 'support',
        'info', 'ticketing'
    ]

    for kw in bad_keywords:
        if kw in email:
            return False

    return True


# =========================
# clean email body
# =========================
def clean_body(text):
    text = str(text)

    # remove forwarded content
    text = text.split('-----Original Message-----')[0]
    text = text.split('----- Forwarded by')[0]

    # remove header lines inside body
    lines = text.split('\n')
    cleaned_lines = []
    for line in lines:
        # remove metadata lines
        if re.match(r'^(Message-ID|Date|From|To|Subject|Mime|Content|X-)', line):
            continue

        # remove cc / bcc lines
        if line.lower().startswith('cc:') or line.lower().startswith('bcc:'):
            continue

        cleaned_lines.append(line)
    text = '\n'.join(cleaned_lines)

    # remove urls and password-like strings
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'password:\s*\S+', '', text, flags=re.I)

    # remove html tags
    text = re.sub(r'<.*?>', ' ', text)

    # remove separators like -----
    text = re.sub(r'-{2,}', ' ', text)

    # normalize whitespace
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


# =========================
# Step 3: clean dataset
# =========================
def clean_data(df):

    # drop rows with missing key fields
    df = df.dropna(subset=['From', 'To', 'Date'])

    # keep only single recipient emails
    df = df[df['To'].apply(lambda x: isinstance(x, str) and ',' not in x)]

    # normalize case
    df['From'] = df['From'].str.lower()
    df['To'] = df['To'].str.lower()

    # remove strange fields like x-cc
    df = df[~df['To'].str.startswith('x-')]

    # filter invalid emails
    df = df[df['From'].apply(is_valid_email)]
    df = df[df['To'].apply(is_valid_email)]

    # remove group emails
    df = df[~df['To'].str.contains('all', na=False)]
    df = df[~df['To'].str.contains('group', na=False)]
    df = df[~df['To'].str.contains('everyone', na=False)]
    df = df[~df['To'].str.contains('undisclosed', na=False)]
    df = df[~df['To'].str.contains('recipient list', na=False)]

    # remove self emails
    df = df[df['From'] != df['To']]

    # clean body text
    df['Body'] = df['Body'].apply(clean_body)

    # add subject to body
    df['Body'] = df['Subject'] + " " + df['Body']

    # remove empty text
    df = df[df['Body'].str.strip() != ""]

    # remove duplicate emails
    df = df.drop_duplicates(subset=['From', 'To', 'Date', 'Body'])

    # =========================
    # time processing
    # =========================

    # remove (PDT) etc
    df['Date'] = df['Date'].str.replace(r'\s*\(.*\)', '', regex=True)

    # parse datetime with timezone
    df['Date'] = pd.to_datetime(
        df['Date'],
        format='%a, %d %b %Y %H:%M:%S %z',
        errors='coerce',
        utc=True
    )

    # remove timezone info
    df['Date'] = df['Date'].dt.tz_localize(None)

    df = df.dropna(subset=['Date'])

    print(f"[INFO] cleaned size: {len(df)}")

    return df


# =========================
# Step 4: build pairs
# =========================
def build_pairs(df):

    # treat A->B and B->A as the same pair
    def make_pair(row):
        a = row['From']
        b = row['To']
        return tuple(sorted([a, b]))

    df['pair'] = df.apply(make_pair, axis=1)
    return df


# =========================
# Step 5: filter valid pairs
# =========================
def filter_valid_pairs(df):

    grouped = df.groupby('pair')

    # keep pairs with enough interactions
    valid_groups = {
        k: v.sort_values(by='Date')
        for k, v in grouped
        if len(v) >= MIN_EMAILS_PER_PAIR
    }

    print(f"[INFO] valid pairs: {len(valid_groups)}")
    return valid_groups


# =========================
# Step 6: sample pairs
# =========================
def sample_pairs(valid_groups):

    random.seed(RANDOM_SEED)

    pairs = list(valid_groups.keys())

    if len(pairs) < NUM_PAIRS:
        selected_pairs = pairs
    else:
        selected_pairs = random.sample(pairs, NUM_PAIRS)

    print(f"[INFO] selected pairs: {len(selected_pairs)}")
    return selected_pairs


# =========================
# Step 7: build dataset
# =========================
def build_sample_dataset(valid_groups, selected_pairs):

    df_sample = pd.concat([valid_groups[p] for p in selected_pairs])

    # sort by pair and time
    df_sample = df_sample.sort_values(by=['pair', 'Date']).reset_index(drop=True)

    print(f"[INFO] final size: {len(df_sample)}")
    return df_sample

# =========================
# Step 8: split train/test by pair
# =========================
def split_train_test(df, test_size=0.2):

    # get all unique pairs
    pairs = df['pair'].unique()

    # fixed random seed
    random.seed(RANDOM_SEED)

    pairs = list(pairs)
    random.shuffle(pairs)

    # split index
    split_idx = int(len(pairs) * (1 - test_size))

    train_pairs = pairs[:split_idx]
    test_pairs = pairs[split_idx:]

    # build datasets
    train_df = df[df['pair'].isin(train_pairs)].reset_index(drop=True)
    test_df = df[df['pair'].isin(test_pairs)].reset_index(drop=True)

    print(f"[INFO] train size: {len(train_df)}")
    print(f"[INFO] test size: {len(test_df)}")

    return train_df, test_df

# =========================
# Step 9: save result
# =========================
def save_dataset(df, filepath):

    df = df[['From', 'To', 'Date', 'Body', 'pair']]
    df.to_csv(filepath, index=False)

    print(f"[INFO] saved to: {filepath}")


# =========================
# main function
# =========================
def main():

    df = load_raw_data(INPUT_FILE)
    df = extract_structured_fields(df)
    df = clean_data(df)
    df = build_pairs(df)

    valid_groups = filter_valid_pairs(df)
    selected_pairs = sample_pairs(valid_groups)

    df_sample = build_sample_dataset(valid_groups, selected_pairs)

    # split dataset
    train_df, test_df = split_train_test(df_sample)

    # save both
    save_dataset(train_df, "train.csv")
    save_dataset(test_df, "test.csv")

if __name__ == "__main__":
    main()