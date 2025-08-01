import pandas as pd


deliveries = pd.read_csv(r"C:\Users\HP\Downloads\deliveries.csv")
matches = pd.read_csv(r"C:\Users\HP\Downloads\matches.csv")

matches = matches[['id', 'city', 'winner', 'team1', 'team2']]

merged = deliveries.merge(matches, left_on='match_id', right_on='id')

merged = merged[merged['winner'].notna()]

merged['current_score'] = merged.groupby(['match_id', 'inning'])['total_runs'].cumsum()

merged['ball_number'] = merged['over'] * 6 + merged['ball']
merged['balls_left'] = 120 - merged['ball_number']


first_innings_score = merged[merged['inning'] == 1].groupby('match_id')['total_runs'].sum().reset_index()
first_innings_score.rename(columns={'total_runs': 'target'}, inplace=True)

chasing = merged[merged['inning'] == 2].copy()

chasing = chasing.merge(first_innings_score, on='match_id')

chasing['runs_left'] = chasing['target'] - chasing['current_score']
chasing['wickets'] = chasing['player_dismissed'].notna().groupby(chasing['match_id']).cumsum()
chasing['wickets_left'] = 10 - chasing['wickets']
chasing['crr'] = chasing['current_score'] / (chasing['over'] + chasing['ball'] / 6)
chasing['rrr'] = (chasing['runs_left'] * 6) / chasing['balls_left']

chasing['result'] = (chasing['batting_team'] == chasing['winner']).astype(int)

final_df = chasing[['batting_team', 'bowling_team', 'city', 'runs_left', 'balls_left',
                    'wickets_left', 'target', 'crr', 'rrr', 'result']]

final_df.dropna(inplace=True)
final_df.drop_duplicates(inplace=True)

final_df.to_csv("ipl_data.csv", index=False)
print("✅ Saved: ipl_data.csv")
