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

    int* findAdjacentCellIndices(int idx){
        if (!validCellIndex(idx)){
            return 
        }

    }

    bool validCellIndex(int idx){
        return idx >= 0 && idx < width_*height_;
    }
    // Return index = y * width + x;
    int cellToIndex(const Cell& cell){
        return cell.y*width_ + cell.x;
    }

    // Return cell based on index value
    Cell indexToCell( int idx){
        int x = idx % height_;
        int y = idx / width_;
        return Cell{x,y};
    }

private:
    int width_, height_;
    std::vector<int> grid_; // 0 for empty, 1 for obstacle
};