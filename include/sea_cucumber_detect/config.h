#pragma once
#ifndef DETECT_CONFIG_H
#define DETECT_CONFIG_H

#include "sea_cucumber_detect/common_include.h"

namespace sea_cucumber_detect
{
    class Config
    {
    private:
        static std::shared_ptr<Config> configPtr_;
        static std::shared_ptr<Config> Create();
        cv::FileStorage file_;
        Config(){}; //构造函数私有化使其成为单例模式
    public:
        ~Config(){}

        //设置新的配置文件
        static bool SetParameterFile(const std::string& filename);

        //访问参数值
        //定义模版函数
        template<typename T>
        static T Get(const std::string& key)
        {return T(Config::configPtr_ -> file_[key]);}
        
    };

    // 特化：读取 double 向量
    template<>
    inline std::vector<double> Config::Get<std::vector<double>>(const std::string& key) {
    // 检查 configPtr_ 是否有效
    if (!configPtr_) {
        LOG(ERROR) << "Config not initialized!";
        return std::vector<double>();
    }
    cv::FileNode node = configPtr_->file_[key];
    if (node.type() != cv::FileNode::SEQ) {
        LOG(ERROR) << "Config key " << key << " is not a sequence.";
        return std::vector<double>();
    }
    std::vector<double> vec;
    for (cv::FileNodeIterator it = node.begin(); it != node.end(); ++it) {
        vec.push_back(static_cast<double>(*it));
    }
    return vec;
}
    
} // namespace myslam


#endif