import pandas as pd
import matplotlib.pyplot as plt

# Read the CSV file
df = pd.read_csv('/home/md480/dsagent/react_code/demo.csv')

# Check the column names
print(df.columns)

# Plot the data
plt.plot(df['numbers'], color='red')

# Set the title and labels
plt.title('Numbers from CSV')
plt.xlabel('Index')
plt.ylabel('Value')

# Save the plot to a file
plt.savefig('output.png')

# Close the plot
plt.close()