import pandas as pd
import matplotlib.pyplot as plt

# Read the CSV file
df = pd.read_csv('/home/md480/dsagent/react_code/demo.csv')

# Plot the data
plt.plot(df)
plt.title('Plot from CSV file')
plt.xlabel('Index')
plt.ylabel('Value')
plt.savefig('output.png')
plt.close()