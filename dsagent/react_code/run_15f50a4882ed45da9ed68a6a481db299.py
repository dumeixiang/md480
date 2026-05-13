import pandas as pd
import matplotlib.pyplot as plt

# Read the CSV file
df = pd.read_csv('/home/md480/dsagent/react_code/demo.csv')

# Plot the data
plt.plot(df, color='red')

# Set title and labels
plt.title('Plot from CSV')
plt.xlabel('Index')
plt.ylabel('Value')

# Save the plot to a file
plt.savefig('output.png')
plt.close()