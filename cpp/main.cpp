#include <vector>
#include <array>
#include <queue>
#include <iostream>
#include <stdexcept>
#include <string>
#include <queue>
#include <map>
#include <set>
#include <memory>

enum class CellStatus : int {
    FREE = 0,
    OCCUPIED = 1,
    INVALID = -1
};

struct Node {   // defined largest items first for beter packing
    std::vector<std::shared_ptr<Node>> neighbors;
    NodeId id;
    OccupancyGrid::Cell cell;
};

static constexpr int NO_SOLUTION = -1;
using NodeId = int; // Unique identifier for a node
using NodeMap = std::unordered_map<NodeId, std::shared_ptr<Node>; // Lookup for a Node
using Edge = std::pair<NodeId, NodeId>  // An edge from first NodeId to second NodeId
using EdgeMap = std::unordered_map<NodeId,NodeId> // Defines an edge exists from  key NodeId to Val NodeId
// TODO support edge cost we can make edgeid  
// using EdgeCost = std::unordered_map<Edge,double> edgeCost;

class Search{

    private:
        EdgeMap edge_map_;
        NodeMap node_map_;
        std::shared_ptr<Node> start_;
    public:
        struct Node {
            int id;

        }
}

class OccupancyGrid {
public:
    struct Cell {
        int x, y;
        int idx;

        bool operator==(const Cell& other) const { return x == other.x && y == other.y; }
    };

    struct Node {
    int id;                         // Unique identifier for the node
    std::vector<Node*> neighbors;   // Pointers to connected nodes
    
    // In robotics, we often add spatial data
    int x,y;                  
};


    // Constructor
    OccupancyGrid(int width, int height){
        if ( width < 0 || height < 0){
            std::string message = std::format("Width ({}) or height ({}) cannot be negative", width, height);
            throw std::invalid_argument(message);
        }
        // create initial occupancy grid with free values
        std::array<int, width*height> grid_ = {CellStatus.FREE};
        height_ = height;
        width_ = width;
    };

    // Update a cell's state (0 = free, 1 = obstacle)
    void updateCell(int x, int y, int state){
        if (!validCell(x,y)){
            std::string message = std::format("Invalid cell indices: ({}, {}) is not within a {}x{} grid.", x,y, width_, height_);
            throw std::invalid_argument(message);
            return;
        }
        if (state != 0 || state != 1){
            std::string = std::format("Invalid cell state value of {}. The update cell state must be 0 (free) or 1 (occupied).", state);
            throw std::invalid_argument(message);
        }
        int index = cellToIndex(x,y);
        grid_[index] = state;
    }

    // Find the shortest path distance using BFS
    // Returns -1 if no path exists.
    int findShortestDistance(Cell start, Cell goal){
        if (!validAndFreeCell(start) || !validAndFreeCell(goal)){
            return  -1;
        }
        if (start == goal){
            return 0;
        }

    
        return findShortestPath(start, goal).length();
    }

    /*
    std::vector<int> findShortestPath(Cell start, Cell goal){
        if (!validAndFreeCell(start) || !validAndFreeCell(goal)){
            return {};
        }
        const int start_idx = cellToIndex(start);
        const int goal_idx = cellToIndex(goal);
        std::queue<int> frontier = {start_idx};
        std::array<bool, grid_.length> visited = {False};

        while(frontier.length > 0){
            int curr_cell_idx = frontier.pop();
            if (visited[curr_cell_idx]){
                continue;
            }
            if (curr_cell_idx == 
            visited[curr_cell_idx] = true; 
        }

    }*/

    std::vector<int> findAdjacentCellIndices(int idx){
        std::vector<int> neighbors;
        if (!validAndFreeCellIndex(idx)){
          return neighbors;
        }

        neighbors.reserve(4);
        Cell curr_cell = indexToCell(idx);
        for (int dx = 0; dx <= 1; dx++){
            for (int dy = 0; dy <=1; dy++){
                Cell tmp_cell = Cell(curr_cell.x + dx, curr_cell.y + dy);
                if (validAndFreeCell(tmp_cell)){
                    neighbors.push_back(cellToIndex(tmp_cell));
                }
            }
        }
        return neighbors;
    }

    bool validCellIndex(int idx){
        return idx >= 0 && idx < width_*height_;
    }

    bool validAndFreeCellIndex(int idx){
        return validCellIndex(idx) && (grid_[idx] == CellStatus.FREE);
    }

    bool validAndFreeCell(const& Cell cel){
        return validAndFreeCell(cell.x, cell.y);
    }

    bool validAndFreeCell(const int x, const int y){
        return validAndFreeCellIndex(cellToIndex(x,y));
    }


    // A cell is valid if the x,y values are within the 
    // width and height of the occupancy grid.
    bool validCell(const& Cell cell){
        return validCell(cell.x,cell.y);
    }
    bool validCell(const int x, const int y){
        return (x >=0 && x < width_;) && (y >= 0 && y < height_);
    }

    // Return index = y * width + x;
    int cellToIndex(const Cell& cell){
        return cellToIndex(cell.x, cell.y);
    }
    int cellToIndex(const int x, const int y){
        return y*width_ + x;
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