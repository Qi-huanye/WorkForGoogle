#include "sea_cucumber_detect/config.h"

namespace sea_cucumber_detect{

    std::shared_ptr<Config> Config::configPtr_ = nullptr;

    std::shared_ptr<Config> Config::Create() {
        return std::shared_ptr<Config>(new Config());
    }

    bool Config::SetParameterFile(const std::string &filename){
        if(configPtr_ == nullptr){
            configPtr_ = Config::Create();
        }
        configPtr_ -> file_ = cv::FileStorage(filename.c_str(), cv::FileStorage::READ);
        if(configPtr_ -> file_.isOpened() == false){
            LOG(ERROR) <<"参数文件"<< filename <<"不存在";
            configPtr_ -> file_.release();
            return false;
        }
        return true;
    }
}