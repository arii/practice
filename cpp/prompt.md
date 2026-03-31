
###  "The Efficient Grid Navigator"

### The Scenario
You are building the pathfinding module for a vacuum robot. You need to store a 2D occupancy grid and find the shortest distance from the robot's current position to a target cell. Because the robot has limited memory, you must use a contiguous memory layout (1D array) to represent the 2D space.

### Technical Requirements
1.  **Cache-Friendly Storage**: Use a `std::vector<int>` to store the grid. Map the 2D coordinates $(x, y)$ to a 1D index using the formula: $index = y \times \text{width} + x$.
2.  **Breadth-First Search (BFS)**: Use a queue-based approach to find the shortest distance in an unweighted grid.
3.  **Safety**: Ensure your coordinates are checked against the grid boundaries before every access to prevent memory corruption.

---

### 🛠️ The Class Template

```cpp
#include <vector>
#include <queue>
#include <iostream>

class OccupancyGrid {
public:
    struct Cell {
        int x, y;
        bool operator==(const Cell& other) const { return x == other.x && y == other.y; }
    };

    // Constructor
    OccupancyGrid(int width, int height);

    // Update a cell's state (0 = free, 1 = obstacle)
    void updateCell(int x, int y, int state);

    // Find the shortest path distance using BFS
    // Returns -1 if no path exists.
    int findShortestDistance(Cell start, Cell goal);

private:
    int width_, height_;
    std::vector<int> grid_; // 0 for empty, 1 for obstacle
};
```

### Let's start with the Architecture 🏗️

Before we write the search logic, we need to handle our data correctly. When navigating the grid, you'll need to check the neighbors (Up, Down, Left, Right) of your current cell.

**What would be an efficient way to represent these four possible directions in code so you can easily loop through them during your BFS?**