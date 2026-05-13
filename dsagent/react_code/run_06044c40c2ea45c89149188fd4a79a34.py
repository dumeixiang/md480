import pandas as pd
import matplotlib.pyplot as plt

# Read the CSV file
df = pd.read_csv('/home/md480/dsagent/react_code/demo.csv')

# Assuming the data is numerical and there is only one column
# If there are multiple columns, you can specify the column name in the plot function
df.plot()

# Set plot title and labels
plt.title('Plot from CSV file')
plt.xlabel('Index')
plt.ylabel('Value')

# Display the plot
plt.show()