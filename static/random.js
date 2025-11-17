var altIndex = 0;
var vSpIndex = 0;
var yawIndex = 0;
var gSpIndex = 0;
var sgnIndex = 0;
var batIndex = 0;
var gpsIndex = 0;
var gcsIndex = 0;
var modIndex = 0;
var lcnIndex = 0;
var gcsIndexNegative = 37;
var gSpIndexNegative = 0;
var altIndexNegative = 0;
var fnlAltParam = 0;
var fnlGcsParam = 0
var increaseYawAndGsInterval
var decreaseYawAndGsInterval
const data = JSON.parse(window.localStorage.getItem('warhawkdata'))

const randomDataFiller = () => {
    const did = document.getElementById('did')
    did.innerText = data.drnstr
    const dsyn = document.getElementById('dsyn')
    dsyn.innerText = 'In-Sync'
    const dscr = document.getElementById('dscr')
    dscr.innerText = 'Active'
    const lcn = document.getElementById('lcn')
    lcn.innerText = data.lcn.substring(0, 20)
    const rng = document.getElementById('rng')
    rng.innerText = data.rng
    const mde = document.getElementById('mde')
    mde.innerText = 'Rescue Mode'
    const spr = document.getElementById('spr')
    spr.innerText = data.spr
    const payMount = document.getElementById('payMount')
    payMount.innerText = data.pld
    const trn = document.getElementById('trn')
    trn.innerText = 'Grass'
    const flt = document.getElementById('flt')
    flt.innerText = 1
    const sts = document.getElementById('sts')
    sts.innerText = 'Starting'
    const sgn = document.getElementById('sgn')
    sgn.innerText = 'Connected'
    const prt = document.getElementById('prt')
    prt.innerText = 'MavLink'
    const payLeft = document.getElementById('payLeft')
    payLeft.innerText = parseInt(data.pld)

    const increaseSignal = () => {
        if (sgnIndex < signalParams.length) {
            const sgnGauge = document.getElementById('sgnGauge')
            sgnGauge.innerText = signalParams[sgnIndex]
            sgnIndex++;
        }
    }

    const decreaseBattery = () => {
        if (batIndex < batteryParams.length) {
            const batGauge = document.getElementById('batGauge')
            batGauge.innerText = batteryParams[batIndex]
            batIndex++;
        }
    }

    const increaseGps = () => {
        if (gpsIndex < gpsParams.length) {
            const gpsGauge = document.getElementById('gpsGauge')
            gpsGauge.innerText = gpsParams[gpsIndex]
            gpsIndex++;
        }
    }

    const increaseMode = () => {
        if (modIndex < modeParams.length) {
            const modGauge = document.getElementById('modGauge')
            modGauge.innerText = modeParams[modIndex]
            modIndex++;
        }
    }

    var altParam = 0.00;
    const increaseAltitudeData = () => {
        if (altIndex < 60) {
            const altGauge = document.getElementById('altParam')
            altGauge.innerText = String(altParam).substring(0, 4)
            const randomFloat = Math.random();
            const randomInt = Math.floor(randomFloat * 100)
            const randomDec = randomInt / 100;
            altParam += randomDec
            altIndex++;

            const vSpGauge = document.getElementById('vspGauge')
            vSpGauge.innerText = randomDec
            const lcnGauge = document.getElementById('lcnGauge')
            lcnGauge.innerHTML = lcnParams[0]
            if (altIndex === 60) {
                fnlAltParam = altParam
                vSpGauge.innerText = 0.01
                increaseYawAndGsCaller()
            }
        }
    }

    const decreaseAltitudeData = () => {
        if (altIndexNegative < 35) {
            const altGauge = document.getElementById('altParam')
            const randomFloat = Math.random();
            const randomInt = Math.floor(randomFloat * 100)
            const randomDec = randomInt / 100;
            fnlAltParam = fnlAltParam - randomDec
            altGauge.innerText = String(fnlAltParam).substring(0, 4)
            altIndexNegative++;

            const vSpGauge = document.getElementById('vspGauge')
            vSpGauge.innerText = randomDec
            const sts = document.getElementById('sts')
            sts.innerText = 'Completed'
            if (altIndexNegative === 35) {
                vSpGauge.innerText = 0.01
                altGauge.innerText = 0.01
            }
        }
    }

    var yawParam = 0.00;
    var gspParam = 0.00
    var gcsParam = 0.01
    const increaseYawAndGs = () => {
        if (gSpIndex < 42.5) {
            const gspGauge = document.getElementById('gspGauge')
            gspGauge.innerText = String(gspParam).substring(0, 4)
            const randomFloat = Math.random();
            const randomInt = Math.floor(randomFloat * 100)
            const randomDec = randomInt / 100;
            gspParam = randomDec
            gSpIndex++;

            const yawGauge = document.getElementById('yawGauge')
            yawGauge.innerText = String(yawParam + randomDec).substring(0, 4)

            const gcsGauge = document.getElementById('gcsGauge')
            gcsGauge.innerText = String(gcsParam + randomDec).substring(0, 4)
            gcsParam = gcsParam + randomDec

            if (lcnIndex < lcnParams.length) {
                const lcnGauge = document.getElementById('lcnGauge')
                lcnGauge.innerHTML = lcnParams[lcnIndex]
                lcnIndex++;
            }


            const sts = document.getElementById('sts')
            sts.innerText = 'In-Progress'
            if (gSpIndex === 42.5) {
                fnlGcsParam = gcsParam
                decreaseYawAndGsCaller(gspParam, yawParam)
                clearInterval(increaseYawAndGsInterval)
            }
        }
    }

    setTimeout(() => {
        const payLeft = document.getElementById('payLeft')
        const payLVal = parseInt(payLeft.innerText)
        payLeft.innerText = payLVal - 1
    }, 300000);

    const decreaseYawAndGs = (gspParam, yawParam) => {
        if (gSpIndexNegative < 42.5) {
            const gspGauge = document.getElementById('gspGauge')
            const randomFloat = Math.random();
            const randomInt = Math.floor(randomFloat * 100)
            const randomDec = randomInt / 100;
            gspParam = gspParam - randomDec
            gspGauge.innerText = String(gspParam).substring(0, 4)
            gSpIndexNegative++;

            const yawGauge = document.getElementById('yawGauge')
            yawGauge.innerText = String(yawParam - randomDec).substring(0, 4)

            const gcsGauge = document.getElementById('gcsGauge')
            gcsGauge.innerText = String(fnlGcsParam - randomDec).substring(0, 4)
            fnlGcsParam = fnlGcsParam - randomDec

            if (lcnIndex < lcnParams.length) {
                const lcnGauge = document.getElementById('lcnGauge')
                lcnGauge.innerHTML = lcnParams[lcnIndex]
                lcnIndex++;
            }

            if (gSpIndexNegative === 42.5) {
                yawGauge.innerText = 0.05
                gcsGauge.innerText = 0.05
                gspGauge.innerText = 0.02
                const lcnGauge = document.getElementById('lcnGauge')
                lcnGauge.innerHTML = lcnParams[0]
                decreaseAltCaller(altParam)
                clearInterval(decreaseYawAndGsInterval)
            }
        }

    }

    const increaseFx = () => {
        const increaseInterval = setInterval(() => {
            increaseAltitudeData()
        }, 1000)
    }

    const increaseYawAndGsCaller = () => {
        increaseYawAndGsInterval = setInterval(() => {
            increaseYawAndGs()
        }, 3000)
    }

    const decreaseYawAndGsCaller = (gspParam, yawParam) => {
        decreaseYawAndGsInterval = setInterval(() => {
            decreaseYawAndGs(gspParam, yawParam)
        }, 3000)
    }

    const decreaseAltCaller = () => {
        const decreaseAltInterval = setInterval(() => {
            decreaseAltitudeData()
        }, 3000)
    }

    const sgnInterval = () => {
        setInterval(() => {
            increaseSignal()
        }, 2000)
    }

    const batInterval = () => {
        setInterval(() => {
            decreaseBattery()
        }, 2000)
    }

    const gpsInterval = () => {
        setInterval(() => {
            increaseGps()
        }, 2000)
    }

    const modeInterval = () => {
        setInterval(() => {
            increaseMode()
        }, 2000)
    }

    sgnInterval()
    batInterval()
    gpsInterval()
    modeInterval()
    setTimeout(() => {
        increaseFx()
    }, 45000);

    const detectHuman = () => {
        const payLeft = document.getElementById('hmDetect')
        const payLVal = parseInt(payLeft.innerText)
        payLeft.innerText = payLVal + 1
    }
    const addLog = () => {
        const appDetect = document.getElementById('detect_log')
        const appOverlay = document.getElementById('app_log_overlay')
        appOverlay.style.display = 'none';
            const detect = document.createElement("div")
            detect.innerHTML = `
            <img class="log__icon" src="../static/images/user.png" alt="">
            <span>
                Person (${lcnParams[6]})
            </span>
        `
            detect.classList.add("log")
            detect.classList.add("bgg")
            detect_log.appendChild(detect)
    }

//    setTimeout(addLog, 189000)
//    setTimeout(addLog, 240000)
//    setTimeout(addLog, 265000)
//    setTimeout(detectHuman, 189000)
//    setTimeout(detectHuman, 240000)
//    setTimeout(detectHuman, 265000)
    setTimeout(addLog, 10000)
    setTimeout(addLog, 13000)
    setTimeout(addLog, 15000)
    setTimeout(addLog, 19000)
    setTimeout(addLog, 21000)
    setTimeout(addLog, 24000)
    setTimeout(addLog, 28000)
    setTimeout(detectHuman, 10000)
    setTimeout(detectHuman, 13000)
    setTimeout(detectHuman, 15000)
    setTimeout(detectHuman, 19000)
    setTimeout(detectHuman, 21000)
    setTimeout(detectHuman, 24000)
    setTimeout(detectHuman, 28000)
}

//setTimeout(randomDataFiller(), 5000)