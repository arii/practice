# Define the compiler
CXX = g++

# Define compiler flags
CXXFLAGS = -Wall -g

# Define the target executable name
TARGET = my_program

# Default rule to build the program
all: $(TARGET)

$(TARGET): main.cpp
	$(CXX) $(CXXFLAGS) -o $(TARGET) main.cpp

# Rule to clean up the generated files
clean:
	rm -f $(TARGET)