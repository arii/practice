#include <iostream>
#include <vector>
#include <string>
#include <mutex>
#include <memory>

class EventManager

{

public:
    void addEventName(const std::string &event_name)
    {
        std::lock_guard<std::mutex> lock(event_list_mtx_);
        event_names_.push_back(event_name);
    }

    void printEventNames() const
    {
        std::lock_guard<std::mutex> lock(event_list_mtx_);
        for (const std::string &name : event_names_)
        {
            std::cout << name << std::endl;
        }
    }

private:
    mutable std::mutex event_list_mtx_;
    std::vector<std::string> event_names_;
};

int main()
{
    std::unique_ptr<EventManager> event_manager = std::make_unique<EventManager>();

    event_manager->addEventName("yoga");

    event_manager->printEventNames();
    return 0;
}