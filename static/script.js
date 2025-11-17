var video_upload = document.getElementById("video_upload")
video_upload.style.display = 'none'

const openVideoForm = () => {
    var video_upload = document.getElementById("video_upload")
    video_upload.style.display = 'flex'
}
const closeVideoForm = () => {
    var video_upload = document.getElementById("video_upload")
    video_upload.style.display = 'none'
}

const fullScreen = () => {
    var log = document.getElementById("log_wrapper")
    var data = document.getElementById("data_wrapper")
    var parent = document.getElementById("vid_parent")
    var video = document.getElementById("video_wrapper")
    var ddata = document.getElementById("drone_data_wrapper")

    if (log.style.display === "none" || data.style.display === "none") {
        log.style.display = 'flex'
        data.style.display = 'flex'
        ddata.style.display = 'flex'
        parent.style.height = '70%'
        video.style.width = '60%'
    } else {
        video.style.width = '100%'
        data.style.display = 'none'
        parent.style.height = '100%'
        log.style.display = 'none'
        ddata.style.display = 'none'
    }
}