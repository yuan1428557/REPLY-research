import pandas as pd


# =========================
# File paths
# =========================

TRAIN_FILE = "train.csv"
TEST_FILE = "test.csv"

OUTPUT_TRAIN = "train_ml.csv"
OUTPUT_TEST = "test_ml.csv"


# =========================
# Build reply label
# =========================

def build_reply_label(df):

    # sort by pair and time
    df = df.sort_values(
        by=['pair', 'Date']
    ).reset_index(drop=True)

    # initialize label
    df['reply'] = 0

    # iterate through rows
    for i in range(len(df) - 1):

        current_pair = df.loc[i, 'pair']
        next_pair = df.loc[i + 1, 'pair']

        current_sender = df.loc[i, 'From']
        next_sender = df.loc[i + 1, 'From']

        # only compare inside same pair
        if current_pair == next_pair:

            # sender changed -> reply
            if current_sender != next_sender:
                df.loc[i, 'reply'] = 1

    return df


# =========================
# Build time gap feature
# =========================

def build_time_gap(df):

    # sort by pair and time
    df = df.sort_values(
        by=['pair', 'Date']
    ).reset_index(drop=True)

    # initialize column
    df['time_gap_hours'] = 0.0

    # iterate rows
    for i in range(1, len(df)):

        current_pair = df.loc[i, 'pair']
        previous_pair = df.loc[i - 1, 'pair']

        # only compare inside same pair
        if current_pair == previous_pair:

            current_time = df.loc[i, 'Date']
            previous_time = df.loc[i - 1, 'Date']

            gap = (
                current_time - previous_time
            ).total_seconds() / 3600

            df.loc[i, 'time_gap_hours'] = gap

    return df


# =========================
# Build interaction count
# =========================

def build_interaction_count(df):

    # sort by pair and time
    df = df.sort_values(
        by=['pair', 'Date']
    ).reset_index(drop=True)

    # cumulative count inside each pair
    df['interaction_count'] = (
        df.groupby('pair')
        .cumcount()
    )

    return df


# =========================
# Build message length
# =========================

def build_message_length(df):

    # count words in body
    df['message_length'] = (
        df['Body']
        .astype(str)
        .apply(lambda x: len(x.split()))
    )

    return df


# =========================
# Process dataset
# =========================

def process_dataset(filepath):

    print(f"[INFO] Loading: {filepath}")

    # load csv
    df = pd.read_csv(filepath)

    # convert datetime
    df['Date'] = pd.to_datetime(
        df['Date'],
        errors='coerce'
    )

    # remove invalid dates
    df = df.dropna(subset=['Date'])

    # build labels and features
    df = build_reply_label(df)

    df = build_time_gap(df)

    df = build_interaction_count(df)

    df = build_message_length(df)

    return df


# =========================
# Main function
# =========================

def main():

    # process train
    train_df = process_dataset(TRAIN_FILE)

    # process test
    test_df = process_dataset(TEST_FILE)

    # save outputs
    train_df.to_csv(
        OUTPUT_TRAIN,
        index=False
    )

    test_df.to_csv(
        OUTPUT_TEST,
        index=False
    )

    # print statistics
    print("\n[INFO] Train reply distribution:")
    print(train_df['reply'].value_counts())

    print("\n[INFO] Test reply distribution:")
    print(test_df['reply'].value_counts())

    print("\n[INFO] Files saved:")
    print(OUTPUT_TRAIN)
    print(OUTPUT_TEST)


# =========================
# Run script
# =========================

if __name__ == "__main__":
    main()